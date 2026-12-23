# Attention Benchmarking

Сравнение механизмов внимания по скорости и потреблению памяти на одном GPU.

## Структура репозитория

- [`src/models/`](src/models/) — общий интерфейс и реестр слоёв FLA. Для MLA добавлен адаптер сжатого кеша под FlashInfer.
- [`src/kernels/`](src/kernels/) — адаптеры готовых ядер FLA, FA2, SDPA и FA4.
- [`benchmarks/`](benchmarks/) — замеры ядер и отдельных слоёв SWA/NSA с FA2 baselines.
- [`configs/`](configs/) — smoke и серии A/F для SWA/NSA.
- [`src/metrics.py`](src/metrics.py) — относительная RMS-ошибка для проверки численной точности.
- [`tests/`](tests/) — проверки численной точности, каузальности, градиентов и декодирования.
- [`docs/`](docs/) — [список архитектур](docs/architectures.md), [протокол замеров](docs/benchmark_protocol.md), [план реализации](docs/plan.md) и [заметки по архитектурам](docs/research/).
- [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`Dockerfile`](Dockerfile) — зависимости и настройка окружения.

Пока пустые каталоги:

- [`results/metrics/`](results/metrics/) и [`results/figures/`](results/figures/) — результаты замеров и графики.
- [`training/`](training/) и [`src/tasks/`](src/tasks/) — код обучения и синтетические задачи.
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
