# Attention Benchmarking

Сравнение механизмов внимания по скорости и потреблению памяти на одном GPU.

## Структура репозитория

- [`src/models/`](src/models/) — общий интерфейс и реестр слоёв FLA. Для MLA добавлен адаптер сжатого кеша под FlashInfer.
- [`src/kernels/`](src/kernels/) — адаптеры готовых ядер FLA, FA2, SDPA и FA4.
- [`benchmarks/`](benchmarks/) — замеры целых слоёв и готовых ядер.

- [`src/metrics.py`](src/metrics.py) — относительная RMS-ошибка для проверки численной точности.
- [`tests/`](tests/) — проверки численной точности, каузальности, градиентов и декодирования.
- [`src/tasks/`](src/tasks/) — генераторы синтетических задач MQAR, Overwrite и Selective Copying.
- [`docs/`](docs/) — [список архитектур](docs/architectures.md), [протокол замеров](docs/benchmark_protocol.md), [план реализации](docs/plan.md) и [заметки по архитектурам](docs/research/).
- [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`Dockerfile`](Dockerfile) — зависимости и настройка окружения.
- [`configs/`](configs/) — сетка замеров и настройки задач.
- [`training/`](training/) — обучение и оценка по [протоколу](docs/training_protocol.md).

Каталоги для результатов

- [`results/metrics/`](results/metrics/) и [`results/figures/`](results/figures/) — результаты замеров и графики.
- [`presentation/`](presentation/) — материалы презентации.


## Эксперименты SWA и NSA

Подробная инструкция аренды/подготовки GPU, запуска, чтения результатов и объяснение
архитектур: [docs/swa_nsa_runbook.md](docs/swa_nsa_runbook.md).

На Linux NVIDIA GPU с установленными зависимостями:

```bash
uv sync --frozen
uv run --frozen python -m pytest -q tests/test_metrics.py tests/test_sparse_harness.py tests/test_sparse_gpu.py
uv run --frozen python -m benchmarks.sparse_suite --config configs/swa_nsa_smoke.json --output results/metrics/swa-nsa-smoke
uv run --frozen python -m benchmarks.sparse_suite --config configs/swa_nsa_af.json --output results/metrics/swa-nsa-af
uv run --frozen --with 'matplotlib==3.10.0' python -m benchmarks.sparse_report --run results/metrics/swa-nsa-af --output results/figures/swa-nsa-af
```

`--dry-run` показывает объём сетки без GPU и без создания результатов. `--resume`
продолжает прерванный прогон при совпадении исходников, конфига и окружения.
Сначала проверяются оба smoke-размера; не прошедшие группы architecture/mode в основную
серию не допускаются. Каждый замер выполняется в отдельном процессе с таймаутом.
Полная сетка содержит 400 точек плюс 30 smoke-проверок; сначала запускайте smoke.
Для быстрой разведки есть сокращённый [конфиг](configs/swa_nsa_quick.json).

Наличие скриптов не означает прохождение CUDA-проверок: опубликованные измерения должны
сопровождаться JSONL, manifest и логами фактического GPU-прогона.

## Замеры слоёв

Запуск из корня проекта в CUDA-окружении. `--length` задаёт длину префикса, для decode измеряется один следующий токен.

```bash
python -m benchmarks.layers --architecture gdn --mode decode --batch 1 --length 512
python -m benchmarks.layer_sweep --architecture full_mha gdn > results/metrics/layers.jsonl
```

Сетка A/F находится в [configs/layers.json](configs/layers.json). Каждая точка запускается в отдельном процессе. Для короткой проверки одного слоя подходят `--warmup 1 --series 1 --repeats 2`.

## Обучение и оценка

```bash
python -m training.train --architecture full_mha --task mqar > results/metrics/mha-mqar.jsonl
```

Аргумент `--task` принимает `mqar`, `overwrite`, `selective_copying`. Параметры генераторов заданы в [configs/tasks.json](configs/tasks.json). Метрики, выбор весов и бюджет эксперимента описаны в [протоколе обучения](docs/training_protocol.md).


## Замеры ядер

После `uv sync --frozen` на CUDA-машине запустите отдельный процесс для каждого бэкенда:

```bash
for backend in eager fa2 sdpa; do
  uv run --frozen python -m benchmarks.kernels --architecture full_mqa \
    --backend "$backend" --batch 1 --length 512 >> results/metrics/full_mqa.jsonl
done
```

Для Linear Attention, GLA, GDN и KDA доступны `eager` и `fla`. Для развёрнутого MLA доступны `eager` и `fa2` на готовых Q/K/V. Для NSA доступны `fla` и `reference`. Последний режим вызывает эталон FLA, в котором pooling и оконное внимание используют готовые GPU-ядра. Чтобы замерить прямой и обратный проходы вместе, используйте `--mode forward_backward`.

FA4 используется для прямого прохода Full Attention, FlashInfer — для декодирования MLA по латентному кешу. Для JIT FlashInfer 0.6.1 нужны CUDA Toolkit, `ninja` и окружение по пути без пробелов.

```bash
mkdir -p "$HOME/.venvs"
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/attention-benchmarking"
export FLASHINFER_WORKSPACE_BASE="$UV_PROJECT_ENVIRONMENT"
uv sync --frozen
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
uv pip install 'torch==2.9.1' 'flash-attn-4==4.0.0b40' 'flashinfer-python==0.6.1'
python -m benchmarks.kernels --architecture full_mqa --backend fa4
python -m pytest tests/test_attention_backends.py
```

Если установлено несколько версий CUDA Toolkit, укажите нужную через `CUDA_HOME`.

## Синтетические задачи

Генераторы возвращают пару CPU-тензоров `torch.long` формы `[num_examples, seq_len]`.
Для loss используйте логиты и метки на одних и тех же позициях с `ignore_index=-100`.
Для обучения и оценки передавайте разные seed. Для всех трёх задач подходят целые seed от 0 до 2³²−1.

```python
from src.tasks import generate_mqar, generate_overwrite, generate_selective_copying

inputs, labels = generate_mqar(num_examples=32, vocab_size=128, seq_len=64, seed=42)
inputs, labels = generate_overwrite(
    num_examples=32, vocab_size=128, seq_len=65, num_keys=8, seed=42
)
inputs, labels = generate_selective_copying(
    num_examples=32, vocab_size=16, seq_len=256, num_tokens_to_copy=16, seed=42
)
```

- MQAR оценивается на позициях запросов. `num_kv_pairs` задаёт число пар и запросов, `num_passes` — число повторов контекста. При `power_a=1` позиции запросов выбираются равномерно, а `random_non_queries` включает шум в незанятых позициях. [Zoology](https://arxiv.org/abs/2312.04927)
- В Overwrite нечётная длина последовательности вмещает пары «ключ–значение» и один финальный запрос. При `replace=True` ответом служит последнее записанное значение. Малый `num_keys` относительно числа записей повышает частоту перезаписи запрошенного ключа. `replace=False` даёт обычный associative recall. [Fast Weight Transformers](https://proceedings.mlr.press/v139/schlag21a.html)
- Selective Copying вставляет пустые токены, сохраняя порядок исходных. Ответы оцениваются на пустых позициях после маркера. [MAD-Lab](https://arxiv.org/abs/2403.17844)

Ревизии исходников указаны в модулях. Тексты лицензий лежат в [`src/tasks/licenses/`](src/tasks/licenses/).
