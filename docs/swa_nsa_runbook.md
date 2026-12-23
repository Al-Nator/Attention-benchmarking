# SWA и NSA: запуск экспериментов

Зона ответственности: SWA и NSA (FLA), готовность слоёв к обучению и замеры по
`benchmark_protocol.md`. Остальные архитектуры команды не меняются. Full MHA/GQA/MQA
запускаются здесь как контрольные FA2-слои на том же GPU.

## 1. Какой сервер нужен

- Для первого запуска подходит **одна RTX 4090 24 GB**, если доступна у команды.
- Для длинных точек удобнее **один A100 80 GB**: больше памяти. Это рекомендация
  по вместимости, а не утверждение, что он быстрее 4090 во всех режимах.
- Linux x86_64, Ubuntu 22.04/24.04, рабочий NVIDIA driver с поддержкой CUDA 12.8,
  минимум 50 GB диска, желательно 8 vCPU и 32 GB RAM. Не брать MIG-раздел вместо
  полной GPU для общего финального сравнения.
- Все финальные сравнения команды выполняются на одном GPU/окружении. 4090 и A100
  не объединяются в один график ускорения.
- На Runpod нужен Pod с SSH. В интерфейсе Connect взять **SSH over exposed TCP**,
  чтобы работали обычные `scp`/`rsync`. Использовать свою уже настроенную SSH-пару;
  приватный ключ не копировать на сервер. Цену и лимит расходов проверить перед арендой.

Источники: [поддерживаемые GPU FlashAttention-2](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support),
[Runpod SSH](https://docs.runpod.io/pods/configuration/use-ssh).

Сейчас в локальной копии нет полученных этим набором скриптов CUDA-результатов.
После выдачи SSH-доступа нужно проверить `nvidia-smi`, поставить окружение и выполнить smoke.

## 2. Перенос текущего кода и установка

Важно перенести **текущую папку с новыми скриптами**, а не только старый commit main.
С Mac можно загрузить архив, созданный в конце подготовки, обычным `scp`:

```bash
# Заменить PORT и HOST значениями из Connect.
scp -P PORT /tmp/attention-swa-nsa.tar.gz root@HOST:/tmp/
ssh -p PORT root@HOST
```

На выделенном сервере:

```bash
mkdir -p /workspace/attention-benchmarking
tar -xzf /tmp/attention-swa-nsa.tar.gz -C /workspace/attention-benchmarking
cd /workspace/attention-benchmarking
nvidia-smi
apt-get update
apt-get install -y gcc libc6-dev python3-venv tmux
python3 -m venv /workspace/uv-bootstrap
/workspace/uv-bootstrap/bin/pip install 'uv==0.9.21'
export PATH="/workspace/uv-bootstrap/bin:$PATH"
uv sync --frozen
export FLA_DISABLE_BACKEND_DISPATCH=1
uv run --frozen python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
```

`uv` установит Python 3.12 и версии из `uv.lock`. Для этих SWA/NSA экспериментов не нужны
FlashInfer или FA4. Не обновлять PyTorch/FLA отдельно поверх lock-файла. Если root/apt
недоступны, использовать подготовленный CUDA/PyTorch Linux-образ с gcc и libc6-dev.
CUDA Toolkit для сборки FA2 не нужен: проект использует готовое wheel под Linux/Python 3.12.

Архив не содержит `.git`, ключей, локального venv и прежних результатов. Поэтому поле
commit при таком переносе будет null; `source_sha256` идентифицирует код, тесты,
конфиги и lock-файл независимо от Git. Сохранить архив рядом с результатами.

## 3. Проверки перед длинным запуском

```bash
uv run --frozen python -m pytest -q tests/test_metrics.py tests/test_sparse_harness.py tests/test_sparse_gpu.py
uv run --frozen python -m benchmarks.sparse_suite \
  --config configs/swa_nsa_smoke.json --output results/metrics/swa-nsa-smoke
```

Тесты сравнивают выходы и градиенты по входу и всем весам, используют три seed,
проверяют причинность и 32 шага decode, включая переход через границу окна SWA.
Для NSA сравнение градиентов фиксирует одинаковые индексы блоков. Динамический top-k
проверяется отдельно, в том числе когда блоков больше, чем бюджет selection.
Эталон NSA использует pooling и локальное ядро из FLA/FA2 — это явно ограниченная
независимость эталона. SWA/full сравниваются с FP32 eager attention.

Smoke: B=1,T/L=128 и B=4,T/L=4096, BF16, H=16,D=64,d_model=1024, все три режима,
пять слоёв — 30 конфигураций. Каждый worker заново проверяет малый oracle, затем
фактическую форму. Выходы decode проверяются отдельно по каждому новому токену.
SWA дополнительно проверяется на отсутствие удерживаемой памяти за пределами окна.

Если smoke не проходит: открыть соответствующий файл в `logs/`, исправить причину,
создать новый каталог прогона. Не менять допуски ради успешного запуска.

## 4. Сначала короткая разведка, затем основная сетка

```bash
# Планирование без GPU/изменения файлов.
uv run --frozen python -m benchmarks.sparse_suite --config configs/swa_nsa_af.json --dry-run

# 90 основных точек и 30 smoke: оценить время и проверить весь pipeline.
uv run --frozen python -m benchmarks.sparse_suite \
  --config configs/swa_nsa_quick.json --output results/metrics/swa-nsa-quick

# Финальная сетка протокола A/F: 400 основных точек и 30 smoke.
uv run --frozen python -m benchmarks.sparse_suite \
  --config configs/swa_nsa_af.json --output results/metrics/swa-nsa-af

# Продолжить прерванный запуск, сохранив и успешные, и неуспешные завершённые точки.
uv run --frozen python -m benchmarks.sparse_suite \
  --config configs/swa_nsa_af.json --output results/metrics/swa-nsa-af --resume
```

Долгий запуск выполнять внутри `tmux new -s attention` (отсоединение: Ctrl-B, D;
возврат: `tmux attach -t attention`). Только один такой прогон одновременно на GPU.
Время и стоимость всей сетки оценивать по фактическому smoke/quick: заранее они не известны.
Каждая конфигурация имеет таймаут 900 секунд, включая JIT и проверку корректности.
Таймаут убивает worker и его дочерние процессы. Прерывание родительского запуска
не является отключением арендованной машины.

Любая неуспешная smoke-точка блокирует основную группу с теми же архитектурой,
режимом, dtype и параметрами. Причина сохраняется в `blocked_cases.json`; численная
ошибка остаётся NUMERICAL_FAIL, а не маскируется как неподдерживаемая архитектура.
Resume требует тот же GPU/UUID, версии зависимостей, исходники и конфиг. Для повторного
измерения завершённых неудачных точек использовать новый каталог.

## 5. Что именно измеряет скрипт

- Полный слой, включая проекции, RoPE, гейты NSA, compression/selection/window и cache update.
- Forward+backward: новый граф и градиенты по входу/всем весам, без накопления `.grad`,
  optimizer и loss. Это стоимость вычислений для обучения, **не обучение модели**.
- Prefill: пустой cache, результат включает подготовленное состояние.
- Decode: один новый токен, история длины L. Снимок cache клонируется и позиция
  восстанавливается **до** CUDA events каждого повтора. Это политика warm-cache;
  копирование может прогревать L2, политика одинакова для всех участников.
- Первый вызов отделён от измерений. Далее минимум 10 прогревов и 100 ms GPU-времени.
  Три серии минимум по 30 повторов; число повторов увеличивается к цели 200 ms/серия.
  Защитный предел — 10 000 повторов. Сохраняются фактические количества и длительности.
- p50, p10/p90 и все latency samples. Разброс медиан серий более 10% отмечается
  `timing_stable=false`; такую точку требуется повторно проверить, а не выбирать лучшую серию.
- Память: отдельный проход, без снимка cache, использованного для тайминга.
  В decode входной префикс освобождается: остаётся только текущий токен и рабочий cache.
  `peak_allocated`, `peak_reserved`, прирост памяти; state logical/allocated считаются отдельно.
  Для decode state указан **до** шага (L), после шага — в `state_after_step`.
  Физическая память считается по уникальным storage. Прямые внешние CUDA allocations
  не входят в PyTorch peak; снимки свободной памяти не выдаются за внешний peak.
- На длинной форме проверяются finite и согласованность full/prefill/decode; независимый
  oracle применяется к малой форме. Это ограничение записывается в correctness и не доказывает
  полную FP32-эквивалентность NSA на всех длинных позициях.

Статусы: OK, OOM, OOM_ESTIMATE (не помещается уже один вход), UNSUPPORTED (нет CUDA,
зависимости или реализованного пути), TIMEOUT, ERROR, NUMERICAL_FAIL. OOM в фазе
проверки означает нехватку памяти **проверке**, а не доказанный OOM измеряемого вызова;
в фазе timing память также нужна для снимка и копии состояния. Поэтому смотреть поле
`phase` и лог, прежде чем трактовать OOM как границу вместимости архитектуры.
Непрошедшие результаты не участвуют в графиках скорости.

## 6. Результаты и графики

```bash
uv run --frozen --with 'matplotlib==3.10.0' python -m benchmarks.sparse_report \
  --run results/metrics/swa-nsa-af --output results/figures/swa-nsa-af
```

Выходы:

- `manifest.json`: среда, GPU/UUID, конфиг и SHA256 исходников;
- `results.jsonl`: измерения, сырые времена, ошибки и фазы;
- `logs/`: полный stdout/stderr каждого процесса;
- `summary.csv`, `smoke_matrix.csv`: сводка и матрица доступных режимов;
- PNG/SVG: latency/throughput от T/L, peak VRAM, logical/allocated state;
- `speedups.csv`: SWA против Full GQA, NSA против Full MQA при одинаковых H_q/H_kv/D;
- `crossovers.json`: первая пара соседних измеренных точек с устойчивым выигрышем.

Не интерполировать ускорение через OOM/TIMEOUT, не считать OOM соперника бесконечным
ускорением. Обгон учитывается лишь при выходе за p10/p90 шум и стабильных сериях.
Графики используют только stage=measurement; smoke не превращается в финальные кривые.
После копирования результатов на Mac остановить аренду в интерфейсе провайдера;
сначала убедиться, что архив исходников, JSONL, manifest и логи сохранены.

## 7. Что объяснить на защите

**SWA:** токен видит последние W токенов, включая себя. Здесь W=512,
`window_size=(W-1,0)`, GQA: H_q=16,H_kv=4. Ограничение реализует FA2, а не dense
матрица с маской. Prefill attention имеет стоимость порядка T·W при T≫W; cache
ограничен W. На малых T выигрыш может исчезнуть из-за накладных расходов.

**NSA (FLA):** три ветви — mean-pooling compression, динамический выбор top-k блоков,
локальное окно. Sigmoid-гейты смешивают результаты. Здесь block_size=64,
block_counts=16, window=512,H_q=16,H_kv=1. Время pooling/top-k входит в замер.
Это вариант FLA, не точное воспроизведение обучаемого compression из исходной статьи.
KV-cache растёт с историей. NSA не строго линейно по T: compressed attention при
фиксированном block_size сохраняет квадратичный член порядка T²/block_size.

**Честное сравнение:** SWA сопоставляется с Full GQA (4 KV-головы), NSA — с Full MQA
(1 KV-голова); Full MHA остаётся общим контрольным baseline. При B=1,D=64,BF16:
SWA при L≥512 хранит 512 KiB K/V; NSA — 256·L bytes, до временных buffers.
Скорость без обучения не говорит о качестве. Для эксперимента обучения команда ещё
должна зафиксировать одну задачу/датасет, модель, бюджет, optimizer и seed для всех архитектур.
Эти скрипты измеряют слои, не заявляют готовые результаты качества.

Источники реализации:
[SWA/Attention FLA 0.6.0](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/attn.py),
[NSA FLA 0.6.0](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/nsa.py),
[NSA reference](https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/nsa/naive.py).


## Дополнение: KLA / GLA

KLA называется `linear` (FLA LinearAttention, ELU+1 с нормализацией).
GLA использует существующую фабрику `LAYERS["gla"]`, expand_k=expand_v=1.
Сами модели и ядра не изменены. Базовый слой сравнения — full_mha;
число параметров слоёв различается и записывается в результатах.

Конфиги: configs/kla_gla_smoke.json, configs/kla_gla_quick.json,
configs/kla_gla_af.json. Быстрый прогон: 18 smoke + 54 измерения.
Используйте новую папку результатов; старый SWA/NSA прогон нельзя возобновлять
с изменённым хешем исходников. На другом GPU повторяется и full_mha.

Проверка:
```bash
export FLA_DISABLE_BACKEND_DISPATCH=1
.venv/bin/python -m pytest -x -v --tb=short tests/test_recurrent_oracle.py tests/test_recurrent_gpu.py
.venv/bin/python -u -m benchmarks.sparse_suite --config configs/kla_gla_quick.json --output results/metrics/kla-gla-quick
/workspace/uv-bootstrap/bin/uv run --frozen --with 'matplotlib==3.10.0' python -m benchmarks.sparse_report --run results/metrics/kla-gla-quick --output results/figures/kla-gla-quick
```

Эталон вычисляет рекуррентное ядро в FP32 на малой длине; входные проекции,
feature maps, выходные norm/gate разделяются с FLA и остаются BF16.
Проверяются выходы и градиенты всех параметров, причинность, 32 шага decode
против полного forward и фиксированное число элементов состояния (включая
нормализатор KLA). Это проверка вычислений, а не обучение на задаче.
GPU-проверки нового дополнения должны пройти до интерпретации замеров.
