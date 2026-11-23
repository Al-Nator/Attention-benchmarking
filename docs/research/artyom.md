# Что берём в бенчмарк

## 1. FlashAttention-2 — полное внимание

- **Зачем:** главный бейзлайн. Самое зрелое ядро полного внимания, с ним сравнивают все «эффективные» архитектуры; на 4090 работает в обоих режимах.
- **Код:** [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention), ядра на CUDA. **Статьи:** [2205.14135](https://arxiv.org/abs/2205.14135), [2307.08691](https://arxiv.org/abs/2307.08691).
- **Установка** (под PyTorch 2.10 колёс нет, идёт сборка): `MAX_JOBS=8 pip install flash-attn==2.8.3.post2 --no-build-isolation`

```python
from flash_attn import flash_attn_func, flash_attn_with_kvcache

out = flash_attn_func(q, k, v, causal=True)                    # обучение; q, k, v: (B, T, H, D)

# генерация: кэш (B, T_max, H, D) выделен заранее, seqlens — int32 (B,)
out = flash_attn_with_kvcache(q_t, k_cache, v_cache, k=k_t, v=v_t, cache_seqlens=seqlens, causal=True)
seqlens += 1
```

- Только fp16 и bf16, размер головы ≤ 256 (ядра под 32/64/96/128/192/256).
- На 4090 обратный проход не работает для размера головы 193–224.
- Состояние при генерации растёт с длиной: `2·B·H·T·D`.

## 2. FlashAttention-4 — полное внимание, новое поколение ядер

- **Зачем:** тот же алгоритм, но новое ядро. Разница с FA2 показывает вклад реализации, а не архитектуры.
- **Код:** [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention), каталог [`flash_attn/cute`](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute) (CuTe DSL, компиляция при первом вызове). **Статья:** [2603.05451](https://arxiv.org/abs/2603.05451).
- **Установка** (отдельное окружение): `pip install "flash-attn-4==4.0.0b40"`

```python
from flash_attn.cute import flash_attn_func

out, _ = flash_attn_func(q, k, v, causal=True)                 # возвращает кортеж; (B, T, H, D)
```

- **На 4090 только прямой проход:** обратный есть лишь для Hopper и Blackwell. В режиме обучения не участвует.
- Отдельное окружение обязательно: конфликт версий `apache-tvm-ffi` с `mamba-ssm`.
- Бета, версию фиксировать. Функции KV-кэша нет; шаг — через `flash_attn_varlen_func(..., seqused_k=...)`.

## 3. Оконное внимание — FlashAttention-2 с `window_size`

- **Зачем:** «оконное внимание» из задания. Настоящее ядро со стоимостью O(T·W), а не маска поверх полного внимания; ставить ничего дополнительно не надо.
- **Код:** [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention), пакет `flash-attn` (аргумент `window_size`). **Статья:** [2307.08691](https://arxiv.org/abs/2307.08691).
- **Установка:** `MAX_JOBS=8 pip install flash-attn==2.8.3.post2 --no-build-isolation`

```python
out = flash_attn_func(q, k, v, causal=True, window_size=(W - 1, 0))   # ровно W видимых ключей
```

- Окно настоящее: ядро пропускает блоки вне окна, стоимость O(T·W) в обоих проходах.
- Генерация: `flash_attn_with_kvcache` с `window_size` либо кэш, обрезанный до окна.
- Состояние при генерации постоянное: `2·B·H·W·D`.

## 4. NSA — разреженное внимание

- **Зачем:** «разреженное внимание» из задания. Единственный вариант, где блоки выбираются по содержимому и есть собственные Triton-ядра с обратным проходом.
- **Код:** [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention), каталог [`fla/ops/nsa`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/nsa) (Triton). **Статья:** [2502.11089](https://arxiv.org/abs/2502.11089).
- **Установка:** `pip install "flash-linear-attention[cuda]==0.6.0"` плюс `flash-attn` из п. 1 (ветвь окна вызывает FA2).

```python
from fla.layers import NativeSparseAttention

layer = NativeSparseAttention(hidden_size=1024, num_heads=16, num_kv_heads=1, head_dim=64,
                              block_size=64, block_counts=16, window_size=512, layer_idx=0)
y, _, cache = layer(x)                                         # x: (B, T, 1024)
```

- Три ветви: сжатые блоки, top-k блоков по содержимому, скользящее окно.
- Ограничения: `num_heads / num_kv_heads` — степень двойки и ≥ 16; `block_size ≥ 2·next_pow2(block_counts)`; размер головы ≤ 128.
- Авторы тестируют только fp16.
- Генерация — через `fla.models.utils.Cache` с `use_cache=True`; хранится вся история, стоимость шага растёт с длиной.

## 5. GLA — линейное внимание

- **Зачем:** «линейное внимание» из задания. Зрелое Triton-ядро, для которого авторы заявляют обгон FlashAttention-2 уже на коротких длинах — это утверждение и проверяем.
- **Код:** [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention), каталог [`fla/ops/gla`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gla) (Triton). **Статья:** [2312.06635](https://arxiv.org/abs/2312.06635), ICML 2024.
- **Установка:** `pip install "flash-linear-attention[cuda]==0.6.0"`

```python
from fla.layers import GatedLinearAttention
from fla.models.utils import Cache

layer = GatedLinearAttention(hidden_size=1024, num_heads=4, expand_k=0.5, expand_v=1.0, layer_idx=0)
y, *_ = layer(x)                                               # обучение; x: (B, T, 1024)

cache = Cache()                                                # генерация, под torch.no_grad()
y_t, _, cache = layer(x[:, t:t+1], past_key_values=cache, use_cache=True)
```

- Состояние слоя постоянное: `H × d_k × d_v` (`cache[0]['recurrent_state']`).
- При `T ≤ 64` слой молча переходит на рекуррентное ядро даже в обучении — сетку длин начинать выше 64.
- Размер чанка не настраивается. Ядро напрямую: `fla.ops.gla.chunk_gla(q, k, v, g)`.

## 6. Gated DeltaNet — DeltaNet-семейство

- **Зачем:** «DeltaNets» из задания. Самый актуальный представитель семейства: delta-правило плюс гейт забывания.
- **Код:** [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention), каталог [`fla/ops/gated_delta_rule`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gated_delta_rule) (Triton). **Статья:** [2412.06464](https://arxiv.org/abs/2412.06464), ICLR 2025.
- **Установка:** `pip install "flash-linear-attention[cuda]==0.6.0"`

```python
from fla.layers import GatedDeltaNet
from fla.models.utils import Cache

layer = GatedDeltaNet(hidden_size=1024, head_dim=64, num_heads=16, expand_v=1, layer_idx=0)
y, *_ = layer(x)                                               # обучение

layer.eval(); cache = Cache()                                  # генерация, под torch.no_grad()
y_t, _, cache = layer(x[:, t:t+1], past_key_values=cache, use_cache=True)
```

- Размер ключа задаётся через `head_dim` (аргумента `expand_k` нет). Состояние: `H × d_v × d_k`, fp32.
- У рекуррентного ядра нет обратного прохода: шаг мерить только под `no_grad` и `.eval()`.
- По умолчанию в слой входит свёртка (`use_short_conv=True`). Ядро напрямую: `fla.ops.gated_delta_rule.chunk_gated_delta_rule(q, k, v, g, beta)`, `chunk_size ∈ {16, 32, 64}`.

## 7. Mamba-2

- **Зачем:** «Mamba» из задания. Единственная из семейства, у кого на 4090 работают оба режима (Mamba v1 и Mamba-3 убраны).
- **Код:** [state-spaces/mamba](https://github.com/state-spaces/mamba), ядро SSD на Triton. **Статья:** [2405.21060](https://arxiv.org/abs/2405.21060), ICML 2024.
- **Установка:** `pip install "mamba-ssm[causal-conv1d]" --no-build-isolation && pip install "apache-tvm-ffi<=0.1.9"`

```python
from mamba_ssm import Mamba2

layer = Mamba2(d_model=768, d_state=128, d_conv=4, expand=2, headdim=64, chunk_size=256).cuda()
y = layer(x)                                                   # обучение; x: (B, T, 768)

conv_state, ssm_state = layer.allocate_inference_cache(batch_size=B, max_seqlen=T)
y_t, conv_state, ssm_state = layer.step(x[:, t:t+1], conv_state, ssm_state)   # строго 1 токен
```

- Обязательно `expand·d_model % headdim == 0`.
- Состояние постоянное: SSM `(B, nheads, headdim, d_state)` плюс состояние свёртки.
- Держать `B·T·d < 2³¹`, иначе молча неверный результат. Мерить в отдельном процессе.

## 8. FlashRNN — LSTM и GRU

- **Зачем:** прямо назван в задании. I/O-оптимизированные ядра классических нелинейных RNN: проверяем, насколько они близки к вниманию по скорости.
- **Код:** [NX-AI/flashrnn](https://github.com/NX-AI/flashrnn), ядра на CUDA. **Статья:** [2412.07752](https://arxiv.org/abs/2412.07752), ICLR 2025.
- **Установка:** `pip install flashrnn==1.0.8` (ядра компилируются при первом вызове: нужны `nvcc`, `g++`, `ninja`, cuBLAS).

```python
from flashrnn import flashrnn

# LSTM: Wx (B, T, 4, H, D), R (4, H, D, D), b (4, H, D);  GRU: Wx (B, T, 3, H, D), R (3, H, D, D), b (4, H, D)
states, last = flashrnn(Wx, R, b, function="lstm", backend="cuda_fused", dtype="bfloat16")
h = states[0]                                                  # (B, T, H, D)

_, last = flashrnn(Wx[:, t:t+1], R, b, states=last, function="lstm", backend="cuda_fused")   # шаг
```

- Готового слоя нет: входную проекцию `x → Wx` (`nn.Linear(d, G·H·D)`) пишем сами и включаем в замер.
- `dtype` задаётся строкой и должен совпадать с типом тензоров.
- **GRU через `cuda_fused` не идёт:** его молча переключают на чередующийся бэкенд `cuda`.
- Перекомпиляция на каждое новое `B`, `H`, `D`; на новую длину — нет. `D` кратно 16.
- Берём только LSTM и GRU на `cuda_fused` / `cuda`; sLSTM, Elman и бэкенд `triton_fused` не берём.

## 9. cuDNN `nn.LSTM` / `nn.GRU` — бейзлайн для RNN

- **Зачем:** точка отсчёта для FlashRNN и ParaRNN. Самое зрелое ядро классических RNN, стоит одну строку кода.
- **Код:** [pytorch/pytorch](https://github.com/pytorch/pytorch), документация [`nn.LSTM`](https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html) и [`nn.GRU`](https://pytorch.org/docs/stable/generated/torch.nn.GRU.html). Установка не нужна.

```python
rnn = torch.nn.LSTM(d, d, batch_first=True).cuda().half()
y, (h, c) = rnn(x)                                             # обучение
y_t, (h, c) = rnn(x[:, t:t+1], (h, c))                         # шаг
```

- Путь cuDNN работает только в fp16/fp32. В bf16 это уже не cuDNN.
- Только одна голова, поэтому сравнение с FlashRNN честное лишь при `H = 1`.

## 10. ParaRNN — ParaGRU и ParaLSTM

- **Зачем:** прямо назван в задании. Единственный способ обучать нелинейные RNN параллельно по длине (метод Ньютона плюс параллельная редукция).
- **Код:** [apple/ml-pararnn](https://github.com/apple/ml-pararnn), CUDA-расширение. **Статья:** [2510.21450](https://arxiv.org/abs/2510.21450), ICLR 2026.
- **Установка** (только из исходников, Python 3.10): `git clone https://github.com/apple/ml-pararnn && cd ml-pararnn && pip install -e . --no-build-isolation`

```python
from pararnn.rnn_cell.gru_diag_mh import GRUDiagMH, GRUDiagMHConfig
from pararnn.rnn_cell.lstm_cifg_diag_mh import LSTMCIFGDiagMH, LSTMCIFGDiagMHConfig

cell = GRUDiagMH(GRUDiagMHConfig(state_dim=1024, input_dim=1024, device="cuda", mode="parallel_FUSED"))
y = cell(x)                                                    # обучение; x: (B, T, 1024)

impl = cell.impl_type                                          # шаг: состояние (B, d_h) у GRU, (B, 2·d_h) у LSTM
state = impl.recurrence_step(x[:, t], state, cell.system_parameters)
```

- Режимы для замера: `parallel_FUSED` и `parallel_CUDA`. `sequential` — только как эталон корректности.
- На Python ≥ 3.11 пакет не импортируется без правки одной строки в `rnn_cell_utils.py`.
- Всегда считает в fp32 и всегда ровно 3 итерации Ньютона.
- `parallel_FUSED` не покрыт тестами авторов: перед замером сверить с `sequential`.
- Изломы по длине ожидаются на T = 4096 (fused GRU), 1024 (fused LSTM), 2048 (`parallel_CUDA`).
- `forward` всегда стартует с нулевого состояния, для генерации нужен прямой вызов `recurrence_step`.

---

## В запасе

- **FlexAttention** — если NSA не заведётся на 4090. Статическая маска и ядро, сгенерированное `torch.compile`. Код: [pytorch/pytorch](https://github.com/pytorch/pytorch) (`torch.nn.attention.flex_attention`), примеры в [meta-pytorch/attention-gym](https://github.com/meta-pytorch/attention-gym). Статья: [2412.05496](https://arxiv.org/abs/2412.05496).
- **DeltaNet** — если останется время; обёртка почти общая с Gated DeltaNet. Код: [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention), файл [`fla/layers/delta_net.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/delta_net.py). Статья: [2406.06484](https://arxiv.org/abs/2406.06484).