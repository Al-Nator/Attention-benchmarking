# Attention benchmarking — shortlist архитектур и реализаций

**Обновлено: 22.11.2026.** Подборка после изучения [LLM Architecture Gallery С. Рашки](https://sebastianraschka.com/llm-architecture-gallery/), технических отчётов и исходников. Цель — **репрезентативные механизмы обработки истории**, а не максимальное число названий LLM. Горизонт работ — до **05.12.2026**; целевое железо — **RTX 4070 Ti SUPER / A100 80 GB** (публикуемые сравнения — на *одном* GPU).

## Термины и границы сравнения

- **PyTorch eager / reference** — эталонный алгоритм из `matmul`, `einsum`, `softmax`, операций над тензорами и, возможно, Python-цикла. Отдельные PyTorch-операции уже используют оптимизированные CUDA-библиотеки, но *вся последовательность* не обязана быть fused.
- **Optimized CUDA/Triton** — специализированное fused/chunked/IO-aware ядро для *того же алгоритма*. Не путать ускорение реализации с изменением механизма attention.
- **PyTorch SDPA** — отдельный **оптимизированный** baseline для softmax attention: `torch.nn.functional.scaled_dot_product_attention` может сам вызывать FlashAttention. **Не считать его eager reference.** `torch.nn.MultiheadAttention` также может использовать быстрые backends.
- Для качества обучаем **небольшие одинаково устроенные модели с нуля** на общих синтетических задачах; для performance оператора обучение не требуется. Сравниваем ядро, а при необходимости — отдельно полный слой (проекции/нормализации/conv). `bf16`, размеры, causal mask, типы состояний и backward должны быть согласованы.

## A. Приоритетный пул

*Примеры моделей ниже относятся к конкретному механизму, не обязательно к идентичной реализации ядра. «Исследовательская модель» означает, что промышленное использование этого варианта не подтверждено.*

### 1. Exact causal softmax attention — MHA / GQA (обязательно, **reference + optimized**)
**Зачем:** главный контрольный baseline, в том числе для KV-cache. MHA → GQA — уменьшение числа KV-голов; FlashAttention — оптимизация **без замены математического softmax attention**. **SWA** замерять как *конфигурацию этого же семейства*, не отдельную кодовую базу.
- **Где используется:** MHA — [GPT-2](https://sebastianraschka.com/llm-architecture-gallery/), [OLMo 2](https://sebastianraschka.com/llm-architecture-gallery/); GQA — [Llama 3](https://sebastianraschka.com/llm-architecture-gallery/), [Qwen3](https://sebastianraschka.com/llm-architecture-gallery/), [MiniMax M2](https://sebastianraschka.com/llm-architecture-gallery/); SWA — [Mistral 7B](https://arxiv.org/abs/2310.06825), [Gemma 4](https://sebastianraschka.com/llm-architecture-gallery/).
- **Papers:** [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [Grouped-Query Attention](https://arxiv.org/abs/2305.13245), [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691); для SWA — [Mistral 7B](https://arxiv.org/abs/2310.06825).
- **Reference:** [FlashAttention tests: `attention_ref`](https://github.com/Dao-AILab/flash-attention/blob/main/tests/test_flash_attn.py), либо свой минимальный PyTorch eager.
- **Optimized:** [FlashAttention-2 (`flash_attn_func`)](https://github.com/Dao-AILab/flash-attention); дополнительно [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html). **MHA/GQA/SWA** — варианты конфигурации, а не 3 независимых архитектуры.

### 2. Kernelized Linear Attention, например ELU+1 (обязательно, **reference + optimized**)
**Зачем:** «нулевая точка» рекуррентной матричной памяти фиксированного размера; позволяет увидеть компромисс простоты, быстрого decoding и ограниченной ёмкости памяти.
- **Где используется:** [Linear Transformer (2020)](https://arxiv.org/abs/2006.16236) и исследовательские модели; для **точно такой ELU+1-формулировки** не подтверждена широкая эксплуатация в актуальных крупных LLM. Не путать с более новыми GLA/GDN/KDA и Lightning Attention.
- **Paper:** [Transformers are RNNs (2020)](https://arxiv.org/abs/2006.16236).
- **Reference:** [FLA `linear_attn/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/linear_attn/naive.py).
- **Optimized:** [FLA `linear_attn`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/linear_attn). В обеих версиях должны совпадать feature map и нормализация.

### 3. Gated DeltaNet (обязательно, **reference + optimized**)
**Зачем:** forget gate + delta-обновление дают содержательный шаг относительно простого linear attention. Практическая актуальность: Qwen3-Next, Qwen3.5/3.6 используют гибрид GDN + глобальное внимание.
- **Где используется:** [Qwen3-Next](https://huggingface.co/docs/transformers/model_doc/qwen3_next), [Qwen3.5 и Qwen3.6](https://huggingface.co/docs/transformers/model_doc/qwen3_5) — гибридные стеки Gated DeltaNet + global attention (не все слои GDN).
- **Paper:** [Gated Delta Networks (2024)](https://arxiv.org/abs/2412.06464).
- **Reference:** [FLA `gated_delta_rule/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py).
- **Optimized:** [FLA `gated_delta_rule`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gated_delta_rule), [NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet).

### 4. Kimi Delta Attention — KDA (обязательно, **reference + optimized**, приоритет выше GLA)
**Зачем:** per-channel decay позволяет тоньше управлять забыванием, чем GDN; современная линия развития линейной памяти. Используется в Kimi Linear и Kimi K3/K3.1.
- **Где используется:** [Kimi Linear 48B-A3B](https://huggingface.co/docs/transformers/model_doc/kimi_linear), [Kimi K3](https://www.kimi.com/en/blog/kimi-k3), [Kimi K3.1 Pro](https://www.amd.com/en/developer/resources/technical-articles/2026/kimi-k3-1-pro-on-amd-instinct-gpus.html). У K3.1 KDA-слои сохранены, а глобальные attention-слои дополнены DSA.
- **Paper:** [Kimi Linear (2025)](https://arxiv.org/abs/2510.26692).
- **Reference:** [FLA `kda/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/naive.py).
- **Optimized:** [FLA `kda`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda), [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear).

### 5. Mamba-2 / SSD (обязательно, **optimized**)
**Зачем:** независимая state-space ветвь с фиксированным состоянием, не обычное attention. Важна для корректного сравнения с гибридами NVIDIA Nemotron 3 (Mamba-2 + GQA).
- **Где используется:** [NVIDIA Nemotron 3 Nano/Super](https://sebastianraschka.com/llm-architecture-gallery/), [Nemotron-H](https://github.com/state-spaces/mamba/blob/main/usage.md), [Falcon-H1](https://github.com/state-spaces/mamba/blob/main/usage.md) — модели с Mamba/SSM-блоками, нередко в гибриде с attention. **Jamba** использует предшествующее семейство Mamba, не служит примером именно Mamba-2.
- **Papers:** [Mamba (2023)](https://arxiv.org/abs/2312.00752), [Mamba-2 / SSD (2024)](https://arxiv.org/abs/2405.21060).
- **Code:** [state-spaces/mamba](https://github.com/state-spaces/mamba), `Mamba2` и SSD-ядра. **Mamba-3** — [paper](https://arxiv.org/abs/2603.15569), [код](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba3.py); пока *резерв*: авторы отмечают ограниченную проверку step kernel на H100.

### 6. Multi-head Latent Attention — MLA (обязательно в обзоре; **reference + optimized при совместимости**)
**Зачем:** принципиально иной подход к уменьшению KV-cache — low-rank латентное представление K/V при сохранении точного softmax внимания. Используется DeepSeek V2/V3 и Kimi K2.x. Особенно важен в **decode**, а не как универсальный линейный prefill.
- **Где используется:** [DeepSeek-V2/V3/R1](https://sebastianraschka.com/llm-architecture-gallery/), [MiniCPM3-4B](https://huggingface.co/docs/transformers/model_doc/minicpm3), [Kimi K2/K2.5](https://sebastianraschka.com/llm-architecture-gallery/); также глобальные слои [Kimi Linear](https://huggingface.co/docs/transformers/model_doc/kimi_linear) и Gated MLA в [Kimi K3](https://docs.nvidia.com/nemo/automodel/latest/nemo-automodel/nemo_automodel/components/models/kimi_k3/config). В DeepSeek-V3.2 поверх MLA добавлен **DSA**.
- **Papers:** [DeepSeek-V2](https://arxiv.org/abs/2405.04434), [DeepSeek-V3](https://arxiv.org/abs/2412.19437).
- **Reference:** [Hugging Face `modeling_deepseek_v2.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v2/modeling_deepseek_v2.py), извлечь небольшой слой, не загружая весь LLM.
- **Optimized кандидат:** [FlashInfer MLA](https://github.com/flashinfer-ai/flashinfer) (`BatchMLAPagedAttentionWrapper`), **только после smoke test на A100/4070**. [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) в текущем CUDA main требует SM100/SM103 — не планировать его на имеющихся GPU.

### 7. Native Sparse Attention — NSA (желательно, **optimized**, при наличии рабочего kernel)
**Зачем:** learned block selection + локальные/сжатые пути вместо жёсткой sparse mask. Представляет **динамическую разреженность**; ближе к реальным long-context механизмам, чем просто SWA.
- **Где используется:** исследовательская **[NSA 27B-модель DeepSeek](https://arxiv.org/abs/2502.11089)**, обученная для проверки метода. **Важно:** DeepSeek-V3.2 и GLM-5 используют **DSA**, а не идентичный NSA; их нельзя записывать в примеры непосредственного внедрения NSA.
- **Paper:** [Native Sparse Attention (2025)](https://arxiv.org/abs/2502.11089).
- **Code:** [fla-org/native-sparse-attention](https://github.com/fla-org/native-sparse-attention), [FLA `nsa`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/nsa).
- **Важно:** в end-to-end latency считать затраты selection/indexing, а не только sparse матмулы. Если GPU/режим не поддерживается, не тратить дни на портирование — оставить в обзоре.

## B. Что в современных SOTA действительно добавляет новые идеи

Это *контекст для статьи/презентации*, не обязательный список отдельных ядер.

| Семейства из [галереи](https://sebastianraschka.com/llm-architecture-gallery/) | Идея | Решение для нас |
|---|---|---|
| **DeepSeek V3.2, GLM-5.x, Kimi K3.1** | **DSA**: динамический выбор дальних токенов, поверх латентного/сжатого cache | Описать как современное продолжение MLA; взять **NSA** как другой sparse-подход для сравнения, **не выдавая NSA за DSA**. [DeepSeek V3.2](https://arxiv.org/abs/2512.02556), [Kimi K3.1 model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro). |
| **DeepSeek V4** | **CSA/HCA**: компрессия по длине истории + sparse/full доступ к сжатому контексту | **Обязательно в обзоре, без обещания benchmark**: новый механизм и тяжёлая реализация. [Paper](https://arxiv.org/abs/2606.19348), [HF reference](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py). |
| **Qwen3-Next/3.5/3.6, Kimi Linear/K3, Nemotron 3** | **Hybrid layers**: 3 GDN + 1 global; 3 KDA + 1 MLA; Mamba-2 + GQA | Если хватит времени — **один маленький 3:1 гибрид** в сравнении качества. Это комбинация уже выбранных операций, не новое kernel family. |
| **Gemma 4, GPT-OSS, MiMo-V2, Step 3.5** | **Sliding-window + global** с разной периодичностью | Не добавлять 4 реализации: замерять SWA в FlashAttention и, опционально, маленький гибрид SWA/global. |
| **xLSTM, LFM2.5** | Рекуррентная матричная память или convolution + occasional attention | Важны как альтернативы attention, но **не приоритет для базового набора**. Если нужен RNN по условию — выбрать один FlashRNN/mLSTM вариант. |
| **MiniMax M2, Kimi K2.5/2.6, другие MoE** | Часто **уже представленные** GQA или MLA; новизна в MoE/обучении | Не включать новые attention-реализации только ради известного имени модели. |

## C. Резерв / что осознанно отложить

- **GLA** — исторический промежуточный шаг, но дублирует GDN по исследовательскому вопросу; **где используется:** исследовательские GLA Transformer из оригинальной статьи, без подтверждённого массового применения именно этого блока в известных современных LLM: [paper](https://arxiv.org/abs/2312.06635), [reference](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gla/naive.py), [optimized](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gla).
- **Gated DeltaNet-2** — интересная новинка 2026 с раздельным erase/write; **где используется:** [исследовательские recurrent/hybrid 1.3B модели NVIDIA](https://github.com/NVlabs/GatedDeltaNet-2), без подтверждённого использования в крупных публичных production-LLM: [paper](https://arxiv.org/abs/2605.22791), [NVlabs repo](https://github.com/NVlabs/GatedDeltaNet-2), [FLA](https://github.com/fla-org/flash-linear-attention). Выбрать вместо KDA *только* если хотите специально исследовать эволюцию delta rule.
- **MoBA** — другая интересная динамическая block-sparse схема; **где используется:** по [сообщению авторов](https://github.com/MoonshotAI/MoBA), внедрялась для long-context запросов Kimi, но без привязки в репозитории к конкретному публичному checkpoint: [paper](https://arxiv.org/abs/2502.13189), [MoonshotAI/MoBA](https://github.com/MoonshotAI/MoBA). **Альтернатива NSA, не обязательно оба**.
- **FlashRNN / mLSTM / ParaRNN** — одна дополнительная группа для первоначальной широкой постановки RNN vs attention; **где используется:** mLSTM — [xLSTM 7B](https://sebastianraschka.com/llm-architecture-gallery/); FlashRNN — реализация ядер для RNN/sLSTM, **не отдельная модель**; ParaRNN — способ параллельного обучения RNN, без подтверждённой крупной production-LLM: [FlashRNN](https://github.com/NX-AI/flashrnn), [mLSTM](https://github.com/NX-AI/mlstm_kernels), [ParaRNN](https://github.com/apple/ml-pararnn). **`torch.nn.LSTM` может использовать cuDNN — не обозначать его naive.**
- **Gated Attention, QK-Norm, RoPE/NoPE, sinks, PagedAttention, FlashAttention-4** — важные модификации или инженерные техники, но не добавлять как отдельные *типы памяти*. FA-4 и актуальные FlashMLA-ядра требуют другого поколения GPU.

## Конкретный scope на две недели

**Для обязательных замеров:** Full MHA/GQA/SWA, Linear Attention, Gated DeltaNet, KDA — **4 пары eager reference ↔ optimized**; Mamba-2 — **optimized**. MLA — хотя бы небольшая PyTorch reference, optimized **только при поддержке**. NSA — **по результатам smoke test**, иначе literature review. Один маленький hybrid — при наличии времени.

**Для обучения (не всех подряд):** Full Attention, GDN, KDA, Mamba-2 (+ MLA или hybrid при готовности) на 1–2 синтетических задачах. **Не обучать большие checkpoint'ы**: сравнивать небольшие блоки в контролируемых конфигурациях.

**Честность сравнения:** отдельно оператор без проекций и целый layer; отдельно forward+backward, prefill, decode; измерять peak VRAM и **реальный размер состояния/KV-cache**. Указывать неизбежные различия между алгоритмами и фиксировать commit, CUDA/PyTorch, dtype, размеры голов и режимы. Выигрыш over Python-loop — прежде всего выигрыш **реализации**, а не доказательство превосходства архитектуры.
