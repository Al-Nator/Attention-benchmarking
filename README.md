# Attention Benchmarking

**13 архитектур, 117 обучений и 195 замеров на одной A100 SXM 80 ГБ.** Сравниваем скорость и память одного слоя в трёх режимах. Для оценки качества каждую архитектуру обучили с нуля на трёх задачах с тремя инициализациями. Первые 99 обучений выполнены на RTX 4090, последние 18 на A100.

[Итоговый отчёт для скачивания](results/unified/index.html) · [Методика и воспроизведение](docs/unified.md) · [Время и память](results/unified/layers.csv) · [Точность](results/unified/quality.csv) · [Исходные данные A100](results/unified-a100/)

Скачайте `results/unified/index.html` и откройте его в браузере. Внутри можно переключать режим, батч и длину контекста. Для презентации доступны [скорость](results/unified/speed.png), [память](results/unified/memory.png) и [качество](results/unified/quality.png).

## Что показал единый прогон

На контексте 16 384 и батче 1 SWA обработала префикс за 0,916 мс, MHA за 3,885 мс. При генерации следующего токена обе заняли около 0,7 мс. У ParaRNN этот шаг занял 0,461 мс, у FlashRNN 0,499 мс. Обе RNN хранят по 4 КиБ состояния на слой. При этом у FlashRNN пик памяти во время обработки префикса достиг 7 354 МиБ против 220 МиБ у MHA.

![Медианы времени по всем 195 конфигурациям](results/unified/speed.png)

Среди новых моделей на Selective Copying средняя точность ParaRNN составила 61,42% против 49,76% у FlashRNN. На удлинённых входах ParaRNN с инициализацией 42 дала нечисловые выходы в трёх дополнительных проверках. Их [пошаговый контроль](results/unified/sequential_control.csv) отделён от основной оценки. Из 195 замеров времени 10 потребовали [перепроверки](results/unified/repeat.csv), два сохранили высокий разброс.

## Предыдущие серии и дополнительные эксперименты

В ранних сериях отдельно изучали контексты до 32 768 токенов, оптимизацию KV-кеша и перенос на новые длины. Для прямого сравнения 13 архитектур используйте единый прогон выше.

[Архивный отчёт по 11 архитектурам](results/study/index.html) · [Научный разбор и источники](docs/study.md) · [Материалы защиты](presentation/defense.md) · [Сводка обучения](results/recall-6c7f63c/README.md)

Для просмотра скачайте `results/study/index.html` и откройте в браузере. Внутри находятся данные, графики и фильтры. Интернет, GPU и запуск Python для просмотра не требуются. GitHub показывает исходный текст HTML.

### Выводы ранних серий

На A100 при B = 1 и L = 32 768 обработка префикса в SWA заняла 1,78 мс против 13,50 у MHA. Генерация одного токена в тех же условиях заняла 0,663 и 0,695 мс соответственно. Для GQA с четырьмя KV-головами обработка префикса заняла 12,89 мс. Разницу со SWA нельзя объяснить только числом голов.

| Один слой, BF16, B = 1, L = 32 768 | Прямой + обратный, мс | Префикс, мс | Следующий токен, мс | Пик при обучении, МиБ |
|---|---:|---:|---:|---:|
| MHA | 47,51 | 13,50 | 0,695 | 867 |
| GQA | 46,22 | 12,89 | 0,637 | 800 |
| MQA | 46,01 | 12,85 | 0,646 | 752 |
| SWA | 6,02 | 1,78 | 0,663 | 800 |
| NSA | 66,82 | 7,27 | 1,359 | 958 |
| KLA | 9,77 | 3,01 | 0,866 | 1 179 |
| GLA | 13,32 | 3,86 | 0,665 | 2 016 |

![Сравнение времени слоя в трёх режимах](results/study/latency_p50_ms-b1.png)

Медианы в [таблице замеров](results/study/timing.csv) относятся к слою вместе с проекциями. Прямой и обратный проходы измерены без оптимизатора. Для шага с AdamW см. [отдельный эксперимент](results/study/train.csv). Пропускная способность, интервалы p10–p90, пики PyTorch и байты кеша приведены отдельно. Порог преимущества перед MHA определяем по двум соседним длинам с p90 метода ниже p10 базы в [сопоставленных парах](results/study/speedup.csv).

В первой серии на RTX 4090 провели 45 обучений. Использовали два блока ширины 1 024, AdamW, 20 эпох и три инициализации. У MHA, SWA и NSA на MQAR точность не ниже 99,9%. При перезаписи только GLA превзошла простое правило повтора последнего значения — 24,40% против 17,03%. В Selective Copying лучшая средняя точность по символам равна 65,49%, при этом почти все полные строки восстановлены неверно. Короткие задачи не проверяют границу окна SWA.

Во второй серии провели ещё 27 обучений. На тех же 1 280 тестовых примерах Overwrite Gated DeltaNet и Kimi Delta Attention ответили правильно во всех трёх запусках. У MLA на этой задаче средняя точность 7,16%, хотя на коротком поиске MQAR она достигает 99,93%. Значит, по одному поиску нельзя судить об умении заменить устаревшее значение. [Результаты обучения](results/study/quality_4090.csv) · [Проверка длинного контекста](results/study/transfer_4090.csv)

В третьей серии обучили GQA, MQA и Mamba-1. Точность GQA и SWA совпала во всех девяти коротких тестах. При переносе вопросов в конец последовательности из 1 024 токенов GQA дала 36,71%, SWA — 0,81%. У Mamba точность копирования составила 99,97% на исходных примерах и 23,74% при другом расположении символов на той же длине. [Точность по инициализациям](results/study/quality_extension.csv) · [Перенос](results/study/transfer_extension.csv).

Все 15 нестабильных случаев RTX измерили повторно вместе с контрольными точками. Порог разброса 10% прошли 13 из 15 после [20 прогревов](results/study/confirmation.csv) и 14 из 15 после [100 прогревов](results/study/warmup.csv). Результаты показаны раздельно.

![Точность одиннадцати архитектур на трёх синтетических задачах](results/study/recall_11.png)

![Проверка переноса на длинный контекст](results/study/transfer.png)

При переносе четырёх запросов MQAR в конец последовательности длиной 1 024 KLA дала **95,55%** верных ответов при 516 КиБ состояния на два слоя. У MHA получилось 41,38% при 8 192 КиБ, у SWA — 0,81% при 1 024 КиБ. Снятие окна у той же SWA подняло точность до 36,73%. На задаче с перезаписью при длине 1 025 все методы близки к случайному ответу. Следующий шаг — проверить, как влияет число хранимых пар при неизменной длине. [Данные по качеству и памяти](results/study/transfer.csv) · [Эксперименты с фиксированными весами](results/study/intervention.csv).

У MHA с четырьмя запросами и префиксом 32 768 резервирование места для 128 токенов сократило медианное время шага с 1,151 до 0,560 мс через PyTorch и до 0,569 мс через [наше ядро Triton](src/kernels/append_kv.py). Пик вырос с 1 280 до 1 796 МиБ. При одном запросе резервирование замедлило шаг. [Все восемь проверок](results/study/cache.csv) показали побитовое совпадение выходов при замене способа записи.

Две дополнительные проверки на CPU с фиксированными весами помогают интерпретировать цифры. [SWA и GQA](results/study/gqa_control.csv) дали одинаковые ответы на 4 032 целевых токенах коротких задач. В [парном тесте перезаписи](results/study/overwrite_distance.csv) точность GLA упала с 58,79% сразу после обновления до 27,28% уже после одной другой записи. [Методика и ограничения](docs/study.md#контрольные-эксперименты-на-cpu).

## Воспроизведение

### Проверка сохранённых результатов без GPU

Для расчёта таблиц и перерисовки графиков достаточно Python 3.12 и CPU-версии PyTorch. Запускайте команды из корня проекта в отдельном окружении. Для Linux x86_64 можно использовать следующий набор.

```bash
python3.12 -m venv .venv-cpu
.venv-cpu/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
.venv-cpu/bin/python -m pip install numpy==2.2.6 pytest==8.4.2 matplotlib==3.10.0
.venv-cpu/bin/python -m pytest -q
.venv-cpu/bin/python -m training.recall_baseline
.venv-cpu/bin/python -m benchmarks.study_report --output results/rebuilt
```

Команда отчёта сверяет квантили с исходными рядами, решения о повторе, идентичность устройства, все эпохи обучения, результаты переноса и выбор темпа обучения. Веса для пересборки не нужны. [Первичные замеры](results/gpu-study/grid) и [повторы](results/gpu-study/retry) хранятся отдельно. В чистой копии нет обученных весов. Файл `results/recall-6c7f63c/SHA256SUMS` включает также хеши этих весов.

### Новый эксперимент на NVIDIA GPU

Linux x86_64, драйвер с поддержкой CUDA 12.8 и BF16, Python 3.12, uv. Для полной сетки использовалась A100-SXM4-80GB. Окружение фиксирует `uv.lock`. Первичная компиляция Triton требует времени. Запуск всей серии требует оплачиваемого GPU, если вы арендуете машину.

```bash
uv sync --frozen --python 3.12
.venv/bin/python -m benchmarks.study grid --dry-run
.venv/bin/python -m training.recall_suite --dry-run
.venv/bin/python -m training.recall_suite --smoke
bash run_study.sh results/reproduction
uv run --frozen --with matplotlib==3.10.0 python -m benchmarks.study_report \
  --root results/reproduction --weights results/reproduction/recall/main
```

Сценарий запускает обучение, аппаратные измерения, сравнение реализаций кеша, подбор темпа обучения и контрольные тесты на сохранённых весах. Флаг `CPU_CHECK=1` дополнительно сопоставляет FP32 на CPU и BF16 на GPU для 64 примеров. Чтобы использовать уже имеющиеся 45 весов и журналы с манифестом, укажите `WEIGHTS=/путь/к/весам` и передайте тот же путь в `--weights`. Для продолжения после прерывания используйте `RESUME=1` только с теми же исходниками, весами, параметрами и GPU. Новый каталог исключает подмешивание опубликованных результатов. Повторный запуск с тем же seed не гарантирует побитовое совпадение обучения.

Для воспроизведения обеих дополнительных проверок при новом запуске задайте `CPU_CHECK=1` перед `bash run_study.sh`. Если обучение уже завершено, можно отдельно использовать полученные веса. Запускайте в окружении с PyTorch 2.9.1 и matplotlib.

```bash
python -m training.gqa_control --weights results/reproduction/recall/main --out results/reproduction/gqa-control/paired.csv
python -m training.overwrite_distance --weights results/reproduction/recall/main --out results/reproduction/overwrite-distance
python -m benchmarks.study_report --root results/reproduction --weights results/reproduction/recall/main
```

### Дополнительная серия на RTX 4090

Для независимого повтора нужен Linux x86_64 с CUDA Toolkit и Python 3.12. Начинайте в чистой копии репозитория. Список 15 исходно нестабильных случаев определён по [первой таблице RTX](results/study/gpu_4090.csv). Скрипт добавляет контрольные случаи и исключает дубликаты. В результате получается 47 замеров, 27 полных обучений GQA, MQA и Mamba-1 и проверка переноса на более длинные последовательности.

```bash
uv sync --frozen --python 3.12
uv pip install -r requirements-extension.txt
uv pip install --no-deps --require-hashes -r requirements-mamba.txt
uv pip check
bash run_extension.sh results/reproduction/confirmation
(cd results/reproduction/confirmation && sha256sum -c SHA256SUMS && cd recall/main && sha256sum -c SHA256SUMS)
OMP_NUM_THREADS=1 FLA_DISABLE_BACKEND_DISPATCH=1 .venv/bin/python -m benchmarks.confirmation \
  --warmup 100 --out results/reproduction/confirmation/warm/layers
(cd results/reproduction/confirmation/warm && sha256sum layers/*.json > SHA256SUMS)
```

Для проверки опубликованных данных достаточно CPU и команды сборки отчёта выше. Если доступны также 27 исходных файлов весов в `results/confirmation-4090/recall/main`, команда `python -m benchmarks.confirmation_report` дополнительно проверит их хеши и содержимое. Новый запуск сохраняйте отдельно от опубликованного, поскольку у него будет своя ревизия и свои контрольные суммы.

### Docker

```bash
docker build --platform linux/amd64 --build-arg REVISION="$(git rev-parse HEAD)" -t attention-itmo .
docker run --rm --platform linux/amd64 -e OMP_NUM_THREADS=1 attention-itmo
```

Полный эксперимент на GPU запускается отдельно на Linux x86_64 с NVIDIA Container Toolkit.

```bash
mkdir -p results/docker
docker run --rm --gpus all -v "$PWD/results/docker:/output" attention-itmo \
  bash run_study.sh /output/reproduction
```

Из опубликованных результатов в контекст сборки входит только `gpu_4090.csv` для выбора повторов. Веса исключены. Данные в примере сохраняются на хосте в `results/docker/reproduction`. Для построения отчёта передайте эту папку в `--root`, а её подкаталог `recall/main` в `--weights`. Для режимов FlashInfer с компиляцией CUDA используйте окружение с полным CUDA Toolkit, как в инструкции для RTX 4090.

## Состав проекта

В новой серии [benchmarks/study.py](benchmarks/study.py) запускает конфигурации последовательно в одном процессе на этап. Старые команды ниже позволяют изолировать отдельные замеры, проверить другие архитектуры или повторить предварительные серии. Для таблиц и графиков выше используется только новая серия и сохранённые результаты обучения.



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

Для MLA, Gated DeltaNet и Kimi Delta Attention есть [контроль операций над состоянием на CPU](docs/study.md#один-запрос-на-cpu) и [замеры полных слоёв на RTX 4090](results/study/gpu_4090.csv). В [сокращённой сетке](configs/extra_layers_quick.json) повторили MHA, GQA и GLA на той же карте. Из 54 точек 39 прошли порог стабильности. При сравнении скорости фильтруйте по `stable=True`, выбирайте одну длину и режим. Исходная сетка из 429 точек на A100 использовала другой способ подготовки кеша.

Для повторения запустите в корне проекта на CUDA-машине с CUDA Toolkit. Укажите свободный каталог для новых результатов. Для JIT-компиляции FlashInfer нужен `ninja` в PATH.

```bash
uv sync --frozen --python 3.12
source .venv/bin/activate
uv pip install 'torch==2.9.1+cu128' 'flashinfer-python==0.6.1' 'ninja==1.13.2'
export FLA_DISABLE_BACKEND_DISPATCH=1 OMP_NUM_THREADS=4 MAX_JOBS=4
python -m benchmarks.extra_gpu --out results/reproduction/extra-gpu
python -m training.recall_suite --architectures gdn kda mla --output results/reproduction/recall
python -m training.transfer --extra --backend cuda --n 1280 --batch 32 \
  --weights results/reproduction/recall/main --out results/reproduction/transfer-cuda
```

[Методика и ограничения](docs/study.md#дополнительная-серия-на-rtx-4090) · [Сырые замеры](results/extra-4090/extra-gpu) · [Окружение](results/extra-4090/packages.txt)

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
