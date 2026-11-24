# Протокол бенчмаркинга

Цель — определить, при каких длинах контекста, размерах батча и размерностях состояния различные механизмы обработки последовательностей выигрывают по latency, throughput и памяти. Список архитектур и реализаций зафиксирован в [architectures.md](architectures.md).

Сравниваем **производительность архитектур** на оптимизированных реализациях и отдельно **эффективность реализаций одного алгоритма** (PyTorch eager vs CUDA/Triton, FA2 vs FA4 и т. д.). Качество и обучение на синтетических задачах относятся к следующему этапу (`training_protocol.md`). Здесь достаточно случайных входов и случайно инициализированных слоёв.

## 1. Аппаратное и программное окружение

> TODO: зафиксировать окружение после согласования и проверки совместимости всех реализаций.

## 2. Уровни бенчмаркинга

| Уровень | Вход | Что включаем в замер | Назначение |
|---|---|---|---|
| Kernel-level | Q/K/V, gates, SSM-параметры, состояние | Полный алгоритм token mixing: все необходимые операции attention/state update, включая нормализацию самого алгоритма и selection | Эффективность алгоритмов и GPU-ядер |
| Layer-level | `x: [B, T, d_model]` | Входные/выходные проекции, RoPE (если предусмотрено), гейты, short convolution, внутренние нормализации, token mixing, работа с cache | Стоимость использования полноценного слоя в модели |

- **Kernel-level — основной эксперимент.** Случайные тензоры создаём заранее на GPU; веса, FFN и прочие части модели не нужны. Например, для FA2 замеряем attention над готовыми Q/K/V, для GDN — gated delta rule над готовыми Q/K/V и гейтами.
- **Layer-level — дополнительное, но самостоятельное сравнение.** Используем готовые слои или тонкие обёртки над ядрами с интерфейсом `[B, T, d_model] → [B, T, d_model]`. Для каждой архитектуры включаем её собственные проекции и дополнительные операции. Не добавляем общий FFN, внешние residual connections, embedding, LM head и loss. Эти слои затем переиспользуем при обучении моделей.
- Не смешиваем уровни: `flash_attn_func` нельзя напрямую сравнивать с целым `Mamba2` или `GatedDeltaNet`. Для Mamba-2 на kernel-level измеряем SSD scan, для NSA — все три ветви с compression и selection. Если backend не позволяет выделить необходимую часть, оставляем только корректно определённый layer-level результат.
- Для пар reference/optimized фиксируем **одинаковые входы, веса, формулу, режим и внешнюю точность**; штатная внутренняя точность может различаться и записывается явно. Сравнение архитектур при одинаковой ширине не означает равные FLOPs, число параметров, ёмкость памяти или качество. Для layer-level между разными архитектурами фиксируем входную/выходную ширину; число параметров и фактические внутренние размерности записываем. Это сравнение стоимости слоя при одинаковом интерфейсе, а не при одинаковом числе параметров или качестве.

## 3. Режимы измерения

Обозначения: `T` — число входных токенов на последовательность в sequence processing; `L` — число токенов уже обработанной истории до очередного шага; `B` — число последовательностей в батче.

| Режим | Что запускаем | Градиенты | Состояние |
|---|---|---|---|
| Forward | Обработка `T` токенов целиком | Выключены | Не требуется возвращать cache/final state |
| Train forward | Forward с сохранением необходимого для autograd | Включены | Cache не нужен |
| Backward | Обратный проход по графу, созданному train forward | Включены | Без cache |
| Forward + backward | Новый forward и вычисление градиентов по `dO` | Включены | Без cache |
| Prefill | Обработка префикса длины `T` для будущей генерации | Выключены | Обязательно получаем готовый KV-cache / final state |
| Decode | Обработка одного нового токена на каждую из `B` последовательностей при истории длины `L` | Выключены | Читаем и обновляем существующий cache/state |

**Главные графики:** forward, forward + backward, prefill, decode. Train forward и backward измеряем отдельно для анализа обучения; не восстанавливаем backward вычитанием независимых медиан.

### Forward и backward

- Для forward/prefill/decode используем `eval()` (для слоя) и `torch.no_grad()` либо единообразно `torch.inference_mode()`. Для train forward и forward+backward — `train()`, autograd, `requires_grad=True` у всех соответствующих непрерывных входов и параметров.
- Для backward заранее создаём тензор входящего градиента `dO` той же формы, что выход. В каждой итерации forward+backward создаём новый граф и вычисляем градиенты, например через `torch.autograd.grad`; не накапливаем `.grad` между итерациями. Для отдельного backward создаём граф до начала измерения, не используем один уже освобождённый граф повторно.
- Optimizer step, loss, загрузка данных, gradient checkpointing и обновление весов не входят в замер. Поэтому это производительность вычислений при обучении, а не время полного training step.
- Если backend поддерживает только forward, измеряем только поддерживаемые режимы (например, FA4 на имеющихся GPU); не подменяем его backward другой реализацией под тем же названием.

### Prefill и decode

- Prefill начинается с пустого состояния. На kernel-level входные проекции уже готовы: для обычного attention K/V могут непосредственно стать cache, если их layout и storage пригодны для последующего decode; иначе учитываем запись/копирование в готовый cache. Для рекуррентного механизма требуется вычислить и вернуть final state. На layer-level учитываем создание состояния из `x` целиком.
- Decode начинается с состояния, полученного после prefill длины `L`, а не с нулевого состояния и не с повторной обработки всей истории. Подаём `q_len=1`, включаем новый токен в доступную историю. Prefill для подготовки выполняется вне тайминга decode. На kernel-level готовые Q/K/V нельзя считать уже заполненным отдельным cache, если для данного decode API требуется его фактически записать. В prefill не включаем заранее выполненное копирование данных в этот cache; учитываем его внутри измерения, если необходимо. Исключаем только создание пустых буферов и генерацию входов. Если backend использует входное storage без копирования, это корректный zero-copy путь.
- Основной decode — **полный шаг** (`decode_step`): чтение истории, вычисление выхода и обновление cache/state. На kernel-level текущие Q/K/V и гейты готовы заранее, на layer-level включены их проекции. Не делаем `torch.cat` с полной историей вручную, если реализация позволяет использовать нормальный заранее выделенный cache; если это часть штатного backend, учитываем и отмечаем её стоимость.
- Для отдельных backend (FA4, FlashInfer MLA) допустим `decode_read`: внимание по готовому cache, уже содержащему новый K/V или латентный вектор, без append/update. Сравниваем его только с другим read-only замером при той же длине доступной истории (`L+1`). Полный шаг через адаптер — основная decode-метрика, если поддерживается. В неё включаем необходимые append, изменение позиции, layout conversions и per-step planning; первоначальное выделение буферов и одноразовый план — вне steady-state тайминга. Если `plan()` нужен при каждом изменении длины, он не является одноразовым.
- Для измерений при фиксированном `L` каждый повтор стартует из эквивалентного состояния и позиции; восстановление снимка, выделение cache и генерация входов — вне тайминга. Проверяем отсутствие накопления истории между повторами. Дополнительно для layer-level можно измерить цепочку из 32 реальных шагов от общего `L` с естественным ростом истории и без сброса состояния внутри серии.
- Не путать causal mask для квадратного attention и decode с неравными `q_len`/`kv_len`: в decode с одним токеном и только валидными прошлыми/текущими K/V все эти ключи доступны. В SDPA в таком случае не ставим слепо `is_causal=True` (верхняя левая маска для прямоугольного случая); для multi-token append нужна корректная маска с учётом смещения.

## 4. Общие варьируемые параметры

### 4.1. Базовая конфигурация

| Параметр | Значение | Примечание |
|---|---|---|
| `B` | 4 | Batch size |
| `T` / `L` | 4096 | Sequence length / длина прошлой истории |
| `H` | 16 | Число query-голов или голов матричного состояния |
| `D` | 64 | Базовая размерность головы (`d_k = d_v = D` там, где применимо) |
| `d_model` | 1024 | Входная ширина слоя (`H × D` для обычного attention) |
| Precision | BF16 | FP16 — дополнительная серия G |

Выбираем 16 голов, в частности, чтобы получить общую конфигурацию с NSA (минимум 16 query-голов на одну KV-голову в выбранном FLA-ядре). Для MLA, NSA и Mamba-2 дополнительно действуют параметры из раздела 5. `d_model` на kernel-level сам по себе не нужен: важны размеры переданных тензоров.

### 4.2. Основные серии

В каждой серии всё, что не указано как варьируемое, фиксируем по базовой конфигурации и разделу 5. **Не перемножаем все значения в одну декартову сетку.**

| Серия | Варьируем | Значения / конфигурации | Что исследуем |
|---|---|---|---|
| A. Длина и батч | `T`, `B` | `T = 128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536`; `B = 1, 4, 16` | Масштабирование, crossover с FA2, память |
| B. Фиксированное число токенов | `(B, T)` | `(16,1024), (8,2048), (4,4096), (2,8192), (1,16384)` | Влияние длины при `B × T = 16384`; число токенов одинаковое, не FLOPs и не peak VRAM |
| C. Размер головы | `D` | `32, 64, 128`; `H=16` | Влияние ширины головы и размера состояния |
| D. Количество голов | `H` | `8, 16, 32`; `D=64` | Параллелизм по головам; рост общего объёма вычислений |
| E. Фиксированная ширина | `(H,D)` | `(8,128), (16,64), (32,32)` | Влияние разбиения `d_model=1024` на головы, без изменения общей ширины |
| F. Decode | `L`, `B` | `L = 128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536`; `B=1,4,16,32` | Стоимость чтения истории / рекуррентного обновления |
| G. Precision (дополнительно) | Input dtype | BF16, FP16; `T/L = 512, 4096, 16384`, `B=1,4`, базовые H/D | Влияние dtype на latency, throughput, память и численную ошибку |

**Ограничения сетки:**

- Серия A: `B=16` до `T=8192`, `B=4` до `T=32768`, `B=1` до `T=65536`. Серия F: `B=32` до `L=16384`; для остальных B пробуем всю сетку, пока хватает памяти.
- Серии A–E — для sequence forward, forward+backward, prefill; F — для decode. При фиксированном `B×T` dense causal attention всё ещё выполняет примерно O(B×T²×H×D), поэтому его вычислительная работа растёт с T, тогда как основные тензоры линейной формы могут оставаться одинакового объёма. Измеряем память, а не предполагаем её постоянной. Train forward и отдельный backward сначала измеряем на репрезентативных точках серии A; для decode дополнительно повторяем C–E при `L=4096`.
- Для больших eager-реализаций заранее оцениваем объём тензоров, запускаем от малых размеров к большим. Если точка не помещается в VRAM, фиксируем `OOM` / `OOM_ESTIMATE`, не уменьшаем B или H только для одного участника сравнения. Например, одна плотная BF16 матрица scores при `B=4,H=16,T=16384` занимает 32 GiB до учёта softmax, градиентов и других тензоров.
- Для повторов около crossover добавляем промежуточные длины (например, 3072, 6144, 12288, 24576); выбор дополнительных точек фиксируем в конфиге, не заменяем ими исходную сетку.
- Для layer-level достаточно сокращённой серии A (`B=1,4`, `T=512,2048,8192,16384`) и F (`B=1,4,16`, `L=512,4096,16384,65536`), плюс ширина `d_model=512,1024,2048` при `D=64`, `B=4,T=4096` / `L=4096`. Для этой серии `H=d_model/64`, где такое определение применимо.
- Не все архитектуры поддерживают каждую точку. Для NSA конфигурации с `H<16` не включаем, для MLA используем допустимые разделённые размеры головы, для SSD — соответствующие размеры `P` и `N`. Неподдерживаемые формы обозначаем `UNSUPPORTED`, не заменяем другими молча.

**Порядок запуска:** сначала A и F на оптимизированных реализациях и доступных reference; затем B–E, сокращённые layer-level серии и архитектурные абляции; G — после основных замеров. При ограниченном времени сохраняем основные графики A/F и сопоставимые точки для reference/optimized; не обязаны исчерпать все дополнительные сочетания backend, режима и параметров.

**Серия G (precision):** повторяем только выбранные точки основных замеров для оптимизированных реализаций, прежде всего forward+backward, prefill и decode; forward-only backend измеряем в поддерживаемом режиме. Сравниваем BF16 и FP16 при одинаковых формах и backend, записываем фактические dtype входов, накопления и состояния. BF16 имеет больший динамический диапазон, но меньшую точность мантиссы (7 явных битов против 10 у FP16); при одинаковых 2 байтах это разные численные свойства, а не степень сжатия. Ускорение не предполагаем заранее. Если FP16 не проходит проверку корректности, не включаем его как валидный speedup. У обоих форматов 2 байта на элемент и одинаковая пиковая производительность Tensor Cores на A100 и RTX 4090 при сопоставимом накоплении FP32, но реальное время не обязано совпадать из-за различий ядер, преобразований и численной устойчивости. Если архитектура поддерживает только один формат, соперников повторно измеряем в этом же формате. Для NSA, где upstream тесты преимущественно FP16, заранее проверяем BF16, а при несовместимости выполняем отдельную FP16-серию NSA + matched GQA/MQA + SWA. FP32/FP64 оставляем для reference-проверок, а не общей performance-сетки: FA2 поддерживает только FP16/BF16. FP8 и квантизацию не включаем. Источники: [A100 specifications](https://www.nvidia.com/en-us/data-center/a100/), [Ada architecture, Appendix A](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf), [FA2 requirements](https://github.com/Dao-AILab/flash-attention).

Количество обучаемых параметров на kernel-level не варьируем. На layer-level сохраняем `num_parameters` для каждого слоя. Сопоставимый параметрический бюджет и одинаковый бюджет обучения — отдельные условия экспериментов качества.

## 5. Варьируемые параметры для каждой архитектуры

Для сравнения архитектур сначала запускаем общие серии с параметрами по умолчанию ниже. Затем проводим **однофакторные** серии специальных параметров сначала при `B=4,T=8192` и decode при `B∈{1,16},L=8192`. Если обнаружен существенный эффект, проверяем его также на длинах 1024 и 32768 (где помещается). Используем только применимые режимы: например, chunk size — sequence, Split-KV — decode. Не перебираем все сочетания. Параметры, не являющиеся независимой осью эксперимента, оставляем фиксированными.

### 5.1. Full Attention — MHA / GQA / MQA

**Реализации:** PyTorch eager, PyTorch SDPA, FlashAttention-2, FlashAttention-4.

| Параметр | База | Варьируем |
|---|---|---|
| `H_q` / `D` | 16 / 64 | Общие серии C–E |
| `H_kv` | 16 (MHA), 4 (GQA) | 16, 8, 4, 2, 1 при `H_q=16` |
| Split-KV | Автовыбор FA2 | При наличии API — отдельная абляция `num_splits=1` vs auto, только decode |

- Для GQA при изменении `H_q` держим отношение `H_q/H_kv=4`, для MHA — 1, для MQA — `H_kv=1`. Сравниваем все варианты при одинаковом `H_q` и `D`; `H_q % H_kv == 0`.
- KV-cache хранит **нереплицированные** K/V. В eager используем broadcasting/группировку, а если промежуточное повторение K/V необходимо, включаем его стоимость во время и peak memory. На layer-level уменьшаем также ширину K/V-проекций.
- FA2: `flash_attn_func` для sequence, `flash_attn_with_kvcache` для decode. FA4: `flash_attn.cute.flash_attn_func`, forward; decode-read при проверенном API. У FA4 проверяем SM80/SM89 и допустимые размерности; в проверенном [CuTe interface](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/interface.py) forward допускает SM8x, backward — нет. `flash_attn_func`/`flash_attn_varlen_func` с правильной маской и уже заполненным cache — возможный decode-read, не специализированный cache-update API. Результаты не интерпретируем как воспроизведение Blackwell-бенчмарков статьи.
- SDPA: фиксируем фактически выбранный backend (`FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION`, `MATH` или конкретный доступный). Один основной SDPA backend на серию; auto-dispatch при желании записываем отдельно. `MATH` — не эквивалент нашего eager reference. При GQA проверяем отсутствие скрытого расширения K/V или учитываем его; `enable_gqa=True` и доступность конкретного backend зависят от версии. Проверяем выбранный путь по forced backend (`sdpa_kernel`) и trace, а не только по тому, что FlashAttention разрешён в настройках.

Логический cache на слой: `B × L × H_kv × (d_k + d_v)` элементов. Число query-голов определяет вычисления attention; GQA уменьшает в первую очередь объём K/V и проекций, а не количество query-key взаимодействий.

**Источники:** [GQA](https://arxiv.org/abs/2305.13245), [FA2 benchmark](https://github.com/Dao-AILab/flash-attention/blob/main/benchmarks/benchmark_flash_attention.py), [FA4, §5](https://arxiv.org/abs/2603.05451), [Flash-Decoding](https://pytorch.org/blog/flash-decoding/), [SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

### 5.2. Sliding Window Attention (SWA)

**Реализация:** FA2, `window_size=(W-1,0)`; `W` включает текущий токен. Не подменяем её dense SDPA с маской (это отдельный backend с другой фактической работой). Reference с локальной маской — только для проверки.

| Параметр | База | Варьируем |
|---|---|---|
| `W` — ширина окна | 512 | 128, 512, 2048, 4096 |
| `H_kv` | 4 при `H_q=16` | 16, 4, 1 (при `W=512`) |

- Сравниваем с Full Attention при одинаковых `H_q,H_kv,D`; обязательно включаем точки с `T<W`, `T≈W` и `T≫W` (и аналогично `L`).
- При decode используем bounded cache с хранением только последних `W` токенов (ring buffer / корректная обрезка). Учитываем стоимость записи и переупорядочивания, если оно требуется. Сам `window_size` не освобождает ранее выделенные K/V. Если backend реально хранит всю историю, обозначаем его как отдельный режим `full_cache`; не приписываем ему O(W) физической памяти.

Логический cache до шага: `B × min(L,W) × H_kv × (d_k+d_v)` элементов (после шага вместо `L` подставляем `L+1`).

**Источники:** [Longformer](https://arxiv.org/abs/2004.05150), [Mistral 7B](https://arxiv.org/abs/2310.06825), [FA2 API](https://github.com/Dao-AILab/flash-attention).

### 5.3. Multi-head Latent Attention (MLA)

**Реализации:** PyTorch reference (expanded/absorbed), FLA `MultiheadLatentAttention` + FA2 для обучения/prefill, FlashInfer `BatchMLAPagedAttentionWrapper(backend="fa2")` для decoding.

| Параметр | База | Варьируем |
|---|---|---|
| `H_q` | 16 | 8, 16, 32 |
| `d_nope / d_rope / d_v` | 64 / 64 / 64 | `(32,32,32), (64,64,64), (128,64,128)` |
| `r_kv = kv_lora_rank` | 512 | 128, 256, 512 (после проверки backend) |
| `r_q = q_lora_rank` | `None` (прямая query-проекция) | Не варьируем в основной серии |
| `page_size` (технический параметр FlashInfer) | 16 | Фиксируем; не является осью эксперимента |

- `D_qk = d_nope + d_rope` до absorption; `D_v = d_v`. Общую серию C применяем к согласованным размерам из таблицы, а не передаём MLA одно произвольное `head_dim`. Для сравнения с обычным MHA/GQA добавляем точки с теми же `H_q,D_qk,D_v`; если FA2 требует padding V, включаем его стоимость и фиксируем фактическую форму. На layer-level сравниваем при одинаковом `d_model`. Для matched-shape сравнения MLA при базовых размерах добавляем dense FA2 с `H_q=16,d_qk=128,d_v=64` (и учитываем padding, если он обязателен). При сравнении с общим D=64 помечаем несовпадение внутренних форм; не интерпретируем его как ускорение одного и того же оператора.
- Обучение и обычный prefill: Q/K/V раскрываются через проекции; FA2 выполняет exact attention. Сам вызов FA2 не измеряет сжатие/проекции — это видно на layer-level. Prefill должен вернуть **сжатый** cache `(c_KV,k_rope)`; штатный FLA-слой с cache может хранить раскрытые K/V, поэтому проверяем реальный cache и адаптируем путь prefill для сохранения латентных векторов. Раскрытый cache — отдельный результат, не заявляем его экономией MLA.
- Decode: matrix absorption, запрос содержит латентную и позиционную части; attention читает `c_KV` и `k_rope`, а не реконструирует K/V для всей истории. Масштаб softmax берём от **исходной** размерности Q/K до absorption (`1/sqrt(d_nope+d_rope)`), а не от `r_kv+d_rope`.
- FlashInfer `plan()` и workspace создаём заранее для fixed-shape `decode_read`; время планирования, cache append и выходную проекцию учитываем отдельно или в полном layer-level шаге, если они нужны в данном API. Не сравниваем latency `run()` с полной стоимостью другого слоя.
- `(r_kv,d_rope)=(512,64)` — основная форма, используемая в тестах FlashInfer. Меньшие ранги — запланированные формы для проверки, не гарантированно поддерживаемые. Если backend ограничен, оставляем optimized только для поддерживаемых форм; сравниваем с reference именно на них. Отдельная точка `(d_nope,d_rope,d_v)=(128,64,128)` приближена к DeepSeek, но не выдаётся за полный DeepSeek-модельный benchmark.

Логический сжатый cache на слой: `B × L × (r_kv + d_rope)` элементов. Отдельно считаем bytes workspace и обязательные метаданные backend. MLA не обязательно экономнее произвольной GQA/MQA: это зависит от `r_kv` и числа KV-голов соперника. Например, базовый MLA хранит 576 элементов на токен; GQA с 4 KV-головами при D=64 — 512, MQA — 128. Сравниваем реальные bytes, включая dtype, а не переносим коэффициент экономии из DeepSeek на уменьшенную конфигурацию.

**Источники:** [DeepSeek-V2, §2.1 и приложение B](https://arxiv.org/abs/2405.04434), [DeepSeek-V3 reference](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py), [FLA MLA layer](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/mla.py), [FlashInfer MLA API](https://docs.flashinfer.ai/api/attention.html#flashinfer.mla.BatchMLAPagedAttentionWrapper), [layout](https://docs.flashinfer.ai/tutorials/kv_layout.html), [MLA benchmark](https://github.com/flashinfer-ai/flashinfer/blob/main/benchmarks/bench_deepseek_mla.py), [MLA tests](https://github.com/flashinfer-ai/flashinfer/blob/main/tests/attention/test_deepseek_mla.py).

### 5.4. Native Sparse Attention (NSA)

**Реализация:** FLA `parallel_nsa` / `NativeSparseAttention`, все три ветви (compression, selection, sliding window). Naive — только для проверки.

| Параметр | База | Варьируем |
|---|---|---|
| `H_q / H_kv` | 16 / 1 | (16,1), (32,2), при возможности (64,4) |
| `D` | 64 | 32, 64, 128 (поддерживаемые формы) |
| `block_size` | 64 | 32, 64, 128 при `block_counts=8` |
| `block_counts` (`top-k`) | 16 | 4, 8, 16, 32 при `block_size=64` |
| `window_size` | 512 | 128, 512, 1024 |

- В FLA отношение `H_q/H_kv` должно быть степенью двойки и не меньше 16; `block_size ≥ 2 × next_power_of_2(block_counts)` для используемого пути selection. Проверяем ограничения конкретной версии; при изменении числа голов сохраняем группу из 16 query-голов. Основной dense baseline для NSA — FA2 с **таким же GQA/MQA**, а не MHA с 16 KV-головами.
- Считаем **все** затраты: pooling/compression, вычисление coarse attention, top-k, sparse attention по выбранным блокам, SWA и смешивание трёх выходов. Индексы не подготавливаем заранее в основном эксперименте. Отдельный selected-only kernel с готовыми индексами допустим для профилирования, но не заменяет NSA.
- При необходимости проводим серию с одинаковым бюджетом выбранных токенов: `(block_size,block_counts)=(32,16),(64,8),(128,4)` — номинально 512 токенов selection. Реальный охват зависит от causal границы, числа доступных блоков и пересечения с локальным окном; не считаем их простую сумму точным числом уникальных токенов.
- `g_cmp`, `g_slc`, `g_swa` — одинаково подготовленные sigmoid-гейты, все ветви активны. На kernel-level гейты готовы, на layer-level считаем их проекции и активации.
- В выбранном FLA коде compression — mean pooling по `block_size`, а не обучаемая компрессия с отдельными длиной и stride из оригинальной NSA. Маркируем **NSA (FLA)**; не заявляем точное воспроизведение DeepSeek-реализации. В проверенном `parallel_nsa` pooling и coarse attention вызываются и при decode; этот расход входит в замер. NSA сокращает число пар в selected/window ветвях, но compression attention по всем сжатым блокам добавляет член порядка O(T²/block_size) при фиксированном размере блока; top-k тоже имеет свою стоимость. Не называем весь NSA строго линейным по T и не считаем фиксированный top-k доказательством постоянного времени decode. Проверяем BF16; при отсутствии поддержки используем отдельную FP16-серию с dense/SWA baselines в FP16.

Cache: вся история K/V (`B × L × H_kv × (d_k+d_v)` элементов) плюс любые фактически сохраняемые compressed/selection-структуры. Временные индексы и pooling учитываем в peak VRAM, а не автоматически в persistent state.

**Источники:** [NSA, §3 и §5](https://arxiv.org/abs/2502.11089), [FLA `parallel_nsa`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/nsa/parallel.py), [NSA layer](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/nsa.py), [NSA tests](https://github.com/fla-org/flash-linear-attention/blob/main/tests/ops/test_nsa.py).

### 5.5. Kernelized Linear Attention (ELU+1)

**Реализации:** FLA `naive_chunk_linear_attn` / `naive_recurrent_linear_attn` и `chunk_linear_attn` / `fused_recurrent_linear_attn`.

| Параметр | База | Варьируем |
|---|---|---|
| `H` | 16 | Общие серии |
| `(d_k,d_v)` | (64,64) | Общие серии; дополнительно `(32,64),(64,128),(128,64)` |
| Feature map / normalization | `ELU(x)+1`, `normalize=True` | Фиксируем |
| Chunk size | Штатный backend; reference — 64 | Не варьируем, если API не позволяет |

- На kernel-level передаём **уже преобразованные** `φ(q),φ(k)` во все реализации; на layer-level включаем ELU+1. Одинаково применяем scale и стабилизацию знаменателя. Не отключаем normalization ради ускорения — это будет другой алгоритм.
- Для честного sequence benchmark используем chunkwise eager, а не только Python-цикл по каждому токену. Для recurrent reference оставляем пошаговый режим. Для prefill reference должен вернуть оба состояния; если готовый chunk-reference возвращает только output, явно добавляем вычисление состояния в адаптер либо используем recurrent reference, обозначив другой путь.
- Prefill/decode передают `(S,z)`: `S` накапливает внешние произведения, `z` — сумму ключевых feature maps. Проверяем, что `normalize=True` явно передан и состояние нормализации обновляется в обоих режимах, в том числе при переходе chunk → recurrent. В проверенном [FLA `utils.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/linear_attn/utils.py) running sum формируется с `output_dtype=k.dtype`; в eager chunk-reference операции также могут остаться в низкой точности. При длинных последовательностях это риск переполнения FP16 в сумме/знаменателе и потери малых приращений BF16 в повторном decode. Тестируем длинные T/L и многократное обновление `z` против FP32 oracle (§8), проверяем finite промежуточных сумм и выхода. Если штатный путь не проходит, не заменяем его молча вариантом без нормализации: маркируем `NUMERICAL_FAIL`; отдельный исправленный путь с FP32 нормализацией/состоянием измеряем под другим implementation ID, включая casts и вычисление знаменателя. Смена точности — явная часть результата.

State: `S:[B,H,d_k,d_v]`, `z:[B,H,d_k]` (или эквивалентная форма с единичной осью). Память не зависит от L. Считаем **оба** тензора по их фактическим dtype.

**Источники:** [Linear Transformers](https://arxiv.org/abs/2006.16236), [FLA reference](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/linear_attn/naive.py), [chunk](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/linear_attn/chunk.py), [recurrent](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/linear_attn/fused_recurrent.py).

### 5.6. Gated Linear Attention (GLA)

**Реализация:** FLA `chunk_gla`, `fused_recurrent_gla`, `GatedLinearAttention`. Eager — только reference корректности.

| Параметр | База | Варьируем |
|---|---|---|
| `H` | 16 | Общие серии |
| `(d_k,d_v)` | (64,64) | Общие серии; `(32,64),(64,128),(128,64)` |
| `expand_k,expand_v` (layer) | 1, 1 | `(0.5,1)` — конфигурация, близкая к исходной GLA; отдельно от общей matched-shape серии |
| Gates | Поканальный decay по ключам | Фиксируем формулу, нормализацию и диапазон |

- Используем `g` как log-decay (например, `logsigmoid` от logits с фиксированным normalizer); reference и optimized должны интерпретировать его одинаково. На kernel-level все входы готовы. На layer-level включаем гейт-проекции, нормализации и output gate штатной архитектуры; фиксируем `gate_logit_normalizer=16`, `feature_map=None`, `use_short_conv=False`.
- Для sequence используем chunk mode, для decode — recurrent. Некоторые версии слоя переключают короткий вход на recurrent даже при `T≤64`; основные sequence lengths ≥128, а в тестах коротких входов проверяем фактический dispatch. Не выдаём смену backend за эффект длины одной и той же реализации.

State: `B × H × d_k × d_v` элементов плюс дополнительные cache-тензоры слоя, если включены. В отличие от ELU+1 linear attention отдельный `z` в стандартной GLA не нужен.

**Источники:** [GLA, §3 и §4.2](https://arxiv.org/abs/2312.06635), [FLA GLA kernels](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gla), [layer](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gla.py).

### 5.7. Gated DeltaNet (GDN)

**Реализации:** FLA `naive_chunk_gated_delta_rule` / `naive_recurrent_gated_delta_rule`, `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule`.

| Параметр | База | Варьируем |
|---|---|---|
| `H`, `d_k` (`head_dim`) | 16, 64 | Общие серии |
| `d_v` / `expand_v` | 64 / 1 | `(d_k,d_v)=(32,64),(64,128),(128,64)` |
| `num_v_heads` | Равно `H` | GVA — отдельно, `num_v_heads/H=2` при поддержке |
| Short convolution (layer) | Включена, `conv_size=4` | Не варьируем в основных сериях |
| Chunk size | Штатный backend | Абляция 16/32/64 только если конкретный API поддерживает |

- `g:[B,T,H]` — log-decay, `beta:[B,T,H]` — write/update gate в `[0,1]` после sigmoid. Нормируем Q/K в соответствии с выбранной GDN-формулой (L2-нормализация и scale). Если используется `use_qk_l2norm_in_kernel`, сравниваем одинаковую математическую операцию и включаем нормализацию в обе стороны либо в обеих выносим наружу. Аналогично для gate activation.
- Sequence: chunkwise eager vs chunkwise optimized, а не только рекуррентный цикл Python. Для decode — recurrent pair, передаём final state из prefill. Не требуем backward от inference-only recurrent backend.
- На layer-level сохраняем штатные short convolution, SiLU, гейты, нормализацию и их параметры. База `expand_v=1` выбрана для сравнения одинаковых форм матричной памяти, а не для воспроизведения всех гиперпараметров Qwen.
- Grouped Value Attention (GVA) не является GQA: при GVA несколько value-голов разделяют Q/K, а число матричных состояний определяется value-головами. Если тестируем GVA, указываем число обоих типов голов и фактические размеры состояния отдельно.

State: `B × H_v × d_k × d_v` элементов (`H_v=H` в базе); плюс cache short convolution на layer-level. Учитываем возможный FP32 state и фактическую раскладку `[K,V]` / `[V,K]`.

**Источники:** [DeltaNet](https://arxiv.org/abs/2406.06484), [GDN, §3 и throughput comparison](https://arxiv.org/abs/2412.06464), [FLA reference](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py), [kernels](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gated_delta_rule), [layer](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py).

### 5.8. Kimi Delta Attention (KDA)

**Реализации:** FLA `naive_chunk_kda` / `naive_recurrent_kda`, `chunk_kda`, `fused_recurrent_kda`.

| Параметр | База | Варьируем |
|---|---|---|
| `H`, `d_k` (`head_dim`) | 16, 64 | Общие серии |
| `d_v` / `expand_v` | 64 / 1 | `(d_k,d_v)=(32,64),(64,128),(128,64)` |
| `num_v_heads` | Равно `H` | Как для GDN, только отдельная GVA-абляция при поддержке |
| Short convolution (layer) | Включена, `conv_size=4` | Фиксируем |
| Chunk size | 64 | 32, 64 (в отдельной абляции, после проверки закреплённой версии) |

- Основное сравнение KDA vs GDN проводится при **одинаковых `B,T,H,d_k,d_v` и dtype состояния** (если backends позволяют), чтобы сопоставить стоимость двух способов decay при одинаковой форме матричной памяти. Это не строгая абляция одной операции: реализации chunkwise-алгоритма также различаются. Если dtype различается, показываем реальное потребление памяти и явно отмечаем отличие.
- `g:[B,T,H,d_k]` — поканальный log-decay, `beta:[B,T,H]` — update gate. В обеих версиях совпадают L2-нормализация, scale, decay/gate activation и initial state. Проверяем, ожидает ли kernel logits или готовые gates; исключаем двойную активацию.
- Sequence — chunkwise reference/optimized; decode — recurrent reference/optimized. На layer-level учитываем более сложные гейт-проекции и short convolution. При сравнении с GDN не подменяем их искусственно одинаковым слоем.

State: `B × H_v × d_k × d_v` элементов плюс cache свёртки. Поканальный гейт увеличивает объём входных данных/вычислений, но сам по себе не требует хранить всю историю гейтов при decode.

**Источники:** [Kimi Linear, §2–3](https://arxiv.org/abs/2510.26692), [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear), [FLA reference](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/naive.py), [kernels](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda), [KDA tests](https://github.com/fla-org/flash-linear-attention/blob/main/tests/ops/test_kda.py).

### 5.9. Mamba-2 / SSD

**Реализация:** `state-spaces/mamba`, SSD Triton (`mamba_chunk_scan_combined`, selective state update), слой `Mamba2` с fused path и `step`. Минимальный SSD — reference корректности, не отдельный performance baseline.

| Параметр | База | Варьируем |
|---|---|---|
| `headdim=P` | 64 | 32, 64, 128 |
| `d_state=N` | 64 (kernel), 128 (layer) | 32, 64, 128, 256 |
| `nheads` | 16 (kernel) | 8, 16, 32; для layer вычисляется из `d_ssm/P` |
| `ngroups` | 1 | 1, 4 (отдельная серия, если decode backend поддерживает) |
| `expand` (layer) | 2 | 1, 2 при фиксированном `d_model` (отдельная серия) |
| `d_conv` | 4 | Фиксируем |
| `chunk_size` | 256 | 64, 128, 256 (отдельная kernel-абляция при поддержке) |

- Kernel-level входы: `X:[B,T,H,P]`, `B_ssm,C_ssm:[B,T,G,N]`, `dt:[B,T,H]`, `A:[H]` (отрицательный устойчивый переход), где `G=ngroups`. `B_ssm` не путать с batch size. `dt` подготавливаем согласно API (положительный после softplus либо logits с включённым softplus, но не оба варианта сразу). Объём состояния `H×P×N` при базе `16×64×64` соответствует базовому размеру матричного состояния GDN/KDA по числу элементов, хотя механизмы и dtype могут различаться.
- На layer-level используем `d_ssm=d_inner=expand×d_model` (без partial-SSM/MLP-ветви); `nheads=d_ssm/P`, `nheads % ngroups == 0`. При `d_model=1024,expand=2,P=64` получается 32 внутренних головы, а не 16. Это нормальное отличие архитектуры; не скрываем его.
- При sequence forward/backward — SSD scan, при prefill возвращаем SSM и convolution states (на kernel-level только SSM-state), при decode — selective state update / `Mamba2.step` с `T_new=1` и подготовленными состояниями. Проверяем штатный fused path и необходимость `causal-conv1d`; backend fallback явно маркируем. Следим за ограничениями индексации и размером промежуточных тензоров.

State: SSM — `B × nheads × P × N`; слой дополнительно хранит convolution cache — `B × d_conv × (d_ssm + 2 × ngroups × N)` элементов при стандартной Mamba-2 конфигурации. Считаем каждый тензор по его dtype (не предполагаем, что весь state всегда FP32).

**Источники:** [Mamba-2 / SSD, §9.3](https://arxiv.org/abs/2405.21060), [SSD algorithm (авторский блог)](https://tridao.me/blog/2024/mamba2-part3-algorithm/), [Mamba2 layer](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py), [minimal SSD](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py), [Triton kernels](https://github.com/state-spaces/mamba/tree/main/mamba_ssm/ops/triton).

## 6. Фиксированные параметры

| Параметр | Правило |
|---|---|
| Hardware | Все сравниваемые точки на одном физическом GPU. Второй GPU — отдельная серия с отдельным идентификатором |
| Precision | BF16 входы/веса — основной режим; FP16 — дополнительная серия G и повтор сравниваемых baselines при несовместимости. FP32/FP64 — для корректности. Внутри каждой точки precision фиксируем |
| Accumulation / state dtype | Штатная точность backend; записываем фактическую. Если reference использует FP32 internally, явно указываем это и не приписываем весь speedup исключительно fusion. Если reference возвращает FP32 вместо ожидаемого BF16/FP16 output, включаем необходимый cast в замер; dtype persistent state фиксируем отдельно |
| TF32 / autocast | Autocast выключен, TF32 для FP32 matmul/cuDNN выключен (включая oracle); фиксируем фактическую политику FP16/BF16 reduced-precision reduction в PyTorch и внутреннюю точность backend. Настройки, которые нельзя изменить, записываем |
| Attention semantics | Causal; dropout=0; без padding в основных сериях; одинаковый softmax scale и маска для эквивалентных реализаций |
| Init / inputs | Фиксированный seed `42` для performance; случайные входы на GPU, без экстремальных значений; одинаковые тензоры/веса для одной пары алгоритмов |
| State initialization | Нулевое состояние для нового prefill; реальное состояние после prefix для decode |
| Execution | Eager Python + штатные специализированные CUDA/Triton-ядра; без внешнего `torch.compile`, CUDA Graphs и квантизации в основной серии |
| Layout | Континуальность/раскладка согласно API; внешний layout задаём единообразно, необходимые внутри операции layout-conversions учитываем. В kernel-level готовая backend-native раскладка допустима и фиксируется |
| Layer | Один token-mixing слой, одинаковый `d_model` в сопоставимых layer-level сериях; без оптимизатора, FFN и внешнего блока |

- Для kernel-level Q/K/V используем `N(0,1)`; для GDN/KDA дополнительно L2-нормализуем Q/K. Гейты генерируем в FP32: `beta=sigmoid(z_beta)`, `g=logsigmoid(z_g)/16`, где logits из `N(0,1)`; для GLA/KDA — поканальный `g`, для GDN — скалярный на голову. Это контролируемое синтетическое распределение, а не утверждение о гейтах обученных моделей. Для чистого SSD: `A=-Uniform(1,16)`, `dt` log-uniform в `[1e-3,1e-1]`, `X,B_ssm,C_ssm` из `N(0,1)`; передаём готовый `dt` (`dt_softplus=False`, `dt_bias=None`), без optional skip `D` и output gate `z`. В полном слое используем штатные параметры и преобразования. Генерацию фиксируем в конфиге; для пары реализаций используем одни и те же значения.
- Варианты `torch.compile`, CUDA Graphs, custom kernels, другие chunk sizes — дополнительные сравнения, а не скрытые настройки основного замера. Если на этапе собственной оптимизации обгоняем eager, полезен также небольшой baseline `torch.compile` для того же reference (при поддержке), чтобы отличить вклад написанного ядра от автоматического fusion; время компиляции отдельно, формы и режим явно фиксируем. CUDA Graph replay при необходимости сравниваем отдельной серией с одинаковой политикой capture/replay для всех участников. Встроенная компиляция/JIT самого Triton/CuTe-ядра допустима и не равна внешнему `torch.compile`.
- Если разные библиотеки требуют несовместимых зависимостей, используем отдельные окружения, но на том же GPU. Фиксируем версии, commit hash, используемый backend и настройки каждого запуска; отличия среды указываем при интерпретации результатов.

## 7. Метрики и методика измерений

### 7.1. Метрики

| Метрика | Расчёт / единицы | Комментарий |
|---|---|---|
| Latency | ms / вызов, p50 и p10–p90 | Отдельно для каждого режима и уровня |
| Throughput (sequence) | `B × T × 1000 / latency_ms`, tokens/s | Для forward, forward+backward, prefill; один токен не удваиваем из-за backward |
| Throughput (decode) | `B × 1000 / latency_ms`, tokens/s | Для одного нового токена на последовательность; latency — время шага батча (аналог TPOT для слоя), а не `latency/B` |
| Peak allocated VRAM | `torch.cuda.max_memory_allocated()`, MiB | Пик тензоров в allocator PyTorch: входы, веса, cache и временные allocations |
| Peak reserved VRAM | `torch.cuda.max_memory_reserved()`, MiB | Диагностическая метрика allocator; не смешиваем с allocated |
| Incremental peak | `peak_allocated − allocated_before`, MiB | Дополнительная память самого вызова; preallocated buffers не исчезают из total peak |
| Persistent state memory | Логические и реально выделенные bytes на слой и на последовательность | KV-cache / matrix state / SSM-state + convolution, metadata; отдельно от peak VRAM |
| Speedup | `latency_baseline / latency_candidate` | Только на одинаковых условиях, >1 означает ускорение |
| Number of parameters | `sum(p.numel())` для слоя | Контекст для layer-level, не метрика качества |
| GPU memory outside allocator | `torch.cuda.device_memory_used()` или NVML, bytes | Диагностика сторонних CUDA allocations; не выдаём разовый снимок за точный пик |

Для логического state/cache считаем полезные элементы по фактическому `element_size()` после prefill длины L, перед decode. Для физически удерживаемой памяти суммируем `untyped_storage().nbytes()` уникальных storage (не `numel()` views): срез финального состояния может удерживать весь исходный буфер. Учитываем capacity, новый слот, padding и округление ёмкости; алиасы не считаем дважды. Память allocator и память живых storage — разные метрики. Отдельно сохраняем размер workspace (в том числе выделенного до тайминга) и не суммируем его повторно с total allocated, если он там уже учтён. PyTorch memory stats не видят прямые CUDA allocations сторонних библиотек. На отдельной свободной GPU сверяем device memory/NVML до и после подготовки и операции; при подозрении на внешние allocations дополнительно измеряем их отдельно или отмечаем ограничение измерения. Не объявляем снимок или редкий NVML polling точным глобальным peak. [PyTorch: Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html). FP32 state может занимать вдвое больше BF16 state даже при одинаковых формах.

FLOPs/s используем только как дополнительную метрику внутри однородного алгоритма, когда корректно известно число операций. Например, для causal dense attention forward без проекций при `d_k=d_v=D`: `FLOPs ≈ 2 × B × H_q × T × (T+1) × D`. Не используем dense FLOPs как фактические FLOPs GDN, NSA или Mamba-2; общие сравнения строим по latency/tokens/s/bytes. Формула считает полезные операции QK и PV (FMA = 2 FLOPs), не softmax, маски, padding tiles или операции, дополнительно выполненные ядром. Для одного decode шага с L прошлыми токенами аналогично `FLOPs ≈ 2 × B × H_q × (L+1) × (d_k+d_v)`. Для SWA число доступных пар равно сумме `min(t,W)` по позициям `t=1..T`. Для GQA/MQA FLOPs attention при фиксированных H_q/D не сокращаются пропорционально H_kv, хотя сокращаются KV traffic и проекции.

**Аналитическая оценка (Roofline)** — для нескольких репрезентативных точек, а не новая обязательная сетка. Как в занятиях 19.09 и 26.09, сопоставляем вычислительную работу F и объём перенесённых байт M: `t_compute = F / P_peak`, `t_memory = M / BW_peak`, `I = F/M` (FLOP/byte), `t_lower ≈ max(t_compute,t_memory)` как идеализированный нижний предел при перекрытии вычислений и переносов. Сумма может быть моделью без перекрытия, но ни одна из формул не предсказывает latency без накладных расходов. M — трафик через выбранный уровень памяти, а не размер всех тензоров или peak VRAM. Для dense eager отдельно учитываем материализацию scores/probabilities; для FA2/FA4 — блочные чтения, повторное использование данных и recomputation; FlashAttention не превращает квадратичное внимание в линейные FLOPs или гарантированно линейный HBM traffic. Для decode рассматриваем минимальное чтение полезных K/V и обновление состояния, а фактический DRAM traffic проверяем профилировщиком; горячий L2 может радикально изменить результат. При наличии Nsight Compute используем [Roofline](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#roofline) с соответствующим dtype/типом вычислительных ядер; иначе приводим теоретические оценки с явными допущениями, без утверждений о достигнутом bandwidth.

### 7.2. Процедура замеров

1. **Smoke test:** запускаем каждую реализацию на малых формах (например, `B=1,T=128`) и базовой конфигурации для всех доступных режимов. Проверяем численную корректность (§8), поддержку dtype, размеры голов, state API и реальный backend. Составляем фактическую матрицу поддерживаемых режимов.
2. **Подготовка:** выделяем входы, веса, `dO`, требуемую ёмкость cache и workspace заранее. Все тензоры на GPU. Для prefill/forward+backward состояние пустое, для decode — подготовлено префиллом. Подготовку вне измеряемого алгоритма не включаем. Сам cache update, selection, layout conversions и нужные операции внутри измеряемого уровня входят в замер.
3. **Прогрев:** предварительно вызываем каждый backend для конкретной формы до завершения JIT/компиляции и autotune, включая backward, если он измеряется. Затем делаем не менее 10 прогревочных вызовов (или 100 ms, выбирая более длительный вариант); для очень долгих операций допускаем меньше вызовов с зафиксированным правилом. Холодный запуск и время компиляции не смешиваем со steady-state.
4. **Тайминг:** `torch.cuda.Event(enable_timing=True)` на том же stream до и после измеряемой операции; синхронизируемся перед серией и после завершения записанных событий. Для очень быстрых stateless/read-only вызовов можно измерять блок вызовов и делить время на их число, одинаково для всех сравниваемых реализаций. Stateful decode с фиксированным L измеряем по отдельным вызовам с подготовкой эквивалентного состояния вне событий либо независимыми буферами; не усредняем растущую историю под видом фиксированного L. Не замеряем асинхронный CUDA-вызов одним `time.time()` без synchronization. GPU elapsed time включает возможные паузы между запусками в stream и не равен сумме чистого времени CUDA kernels.
5. **Повторы:** 3 независимые серии на каждую точку. Цель — минимум 30 измерений на серию и около 200 ms измеряемой работы (для тяжёлых операций допустимо 3–5 повторов за серию с соответствующей отметкой). Сохраняем фактическое число повторов и сырые latency (при группировке вызовов — распределение средних по группам, а не individual-call quantiles). Медиана — основное значение, p10–p90 — разброс; медианы трёх серий дополнительно контролируем на стабильность. При существенном разбросе (>10% между медианами) проверяем нагрузку/частоты и повторяем, не выбирая только лучшие результаты.
6. **Decode:** для фиксированной длины сбрасываем длину cache/initial state вне события, используем одинаковое число append/updates. Если cache восстанавливается копированием, учитываем возможность горячего L2 и применяем один подход ко всем сравнимым backends. Основной режим — повторный steady-state на GPU-resident буферах; явно маркируем cache reuse/reset policy. На нескольких коротких и длинных точках, если footprint сопоставим с L2, можно проверить чувствительность к повторному чтению: отдельная серия с одинаковым L2 eviction вне измеряемого интервала или несколькими независимыми буферами. Не смешиваем её с warm-cache результатами. При чтении cache по длине L, а не L+1, результат не сопоставим с полным шагом. Дополнительно измеряем synchronized wall-clock latency реальной цепочки decode (с CPU dispatch и обязательным per-step `plan`, если требуется). Read-only `run()` с готовым планом маркируем отдельно. Не выдаём CUDA Graph replay за обычный eager decode.
7. **Память:** отдельная серия, без profiler и накопления графов/градиентов. После прогрева, синхронизации и удаления ненужных тензоров вызываем `reset_peak_memory_stats()`, фиксируем `memory_allocated()` перед вызовом, выполняем один репрезентативный вызов, синхронизируем и снимаем `max_memory_allocated()` / `max_memory_reserved()`. В обучении учитываем выходы, saved activations и градиенты в рамках одного свежего forward+backward. Для backward-only дополнительно сохраняем allocated перед backward (граф и saved activations уже живы). Для inference forward не держим ненужный cache; для prefill учитываем реальный cache на выходе, даже если capacity выделена заранее. Пик измеряем с той же границей операции, что и latency. Для decode держим cache живым. Не вызываем `empty_cache()` в тайминге; по возможности изолируем конфигурации в отдельных процессах для чистоты allocator и обработки OOM.
8. **Контроль среды:** никаких конкурирующих процессов на GPU; проверяем загрузку/частоты/температуру, прогоняем реализации поочерёдно или чередуем серии, чтобы не получить thermal bias. Не запускаем profiler во время основных замеров. Для экстремально долгого или ошибочного вызова предусмотрен timeout в отдельном процессе; ошибку записываем, не пропускаем молча.

Для статических kernel microbenchmarks допустим общий helper на базе `triton.testing.do_bench` (warmup/rep задаются в ms). Проверяем реализацию helper в закреплённой версии: политика очистки кэша и способ агрегации могут отличаться от собственного event-тайминга. Для одного графика используем один способ тайминга и cache policy; нельзя часть реализаций измерять с CUDA Graph, а часть обычными вызовами. Для stateful операций helper должен корректно обрабатывать изменения состояния. При необходимости графовый режим выносим в самостоятельную серию.

### 7.3. Результаты и анализ

Каждая строка `results/metrics/` должна содержать как минимум:

```text
architecture, implementation, backend, level, mode, series, config_id,
gpu, environment_id, commit, dtype, state_dtype, B, T, L, H_q, H_kv,
d_k, d_v, d_model, architecture_params, state_layout, num_parameters,
latency_p50_ms, latency_p10_ms, latency_p90_ms, throughput_tokens_s,
peak_allocated_bytes, peak_reserved_bytes, incremental_peak_bytes,
state_logical_bytes, state_allocated_bytes, workspace_bytes,
repeats, timing_method, cache_policy, compile_mode, time_compile_ms,
allocated_before_bytes, device_used_before_bytes, device_used_after_bytes,
status, error
```

Неприменимые параметры — `null`, не нули. Сохраняем конфиги запуска и сырые измерения; необязательные диагностические поля, не измеренные в данном режиме (например, `time_compile_ms`), оставляем `null`; дополнительные архитектурные поля (`W`, `r_kv`, `block_size`, `block_counts`, `d_state`, `chunk_size` и т. д.) — явно в колонках либо структурированном JSON. Статусы: `OK`, `OOM`, `OOM_ESTIMATE`, `UNSUPPORTED`, `TIMEOUT`, `ERROR`, `NUMERICAL_FAIL`. Для статуса не `OK` не рисуем выдуманные значения. На графиках указываем GPU, dtype, уровень, режим и фиксированные параметры.

Основные графики (`results/figures/`):

- Latency / throughput vs `T` (и vs `L` для decode) при отдельных B; фиксированное число токенов — отдельный график.
- Peak VRAM vs `T`, persistent state bytes vs `L` (удобно в логарифмической шкале); отдельно выделенная и логическая память.
- Speedup eager → optimized для Full, Linear, GDN, KDA и проверенных пар MLA; FA2 → FA4 — для совпадающих режимов. Своя оптимизация на следующем этапе — по той же методике и на тех же формах.
- Влияние `H,D`, KV-группировки, окон, размера латента, NSA top-k, размерности матричного/SSM-состояния. Для серии G — парное сравнение BF16/FP16 по latency и памяти на совпадающих точках.
- Crossover points относительно FA2 (MHA и отдельно GQA) для каждого B, dtype, режима и уровня. Считаем выигрыш устойчивым, если он сохраняется на соседних измеренных точках и превышает шум; если crossover между точками, показываем интервал, а не выдумываем точное значение. Если соперник OOM, это граница вместимости, а не измеренное ускорение.

Для анализа узких мест выбираем 2–3 характерные точки (короткая, около crossover, длинная) и запускаем PyTorch Profiler / Nsight Systems; Nsight Compute — при необходимости для конкретного ядра. По семинару 21.09: PyTorch Profiler используем CPU + CUDA activities, `schedule(wait=1,warmup=1,active=3,repeat=1)`, `prof.step()`, `record_shapes=True`, `profile_memory=True` (для отдельной диагностической записи), `record_function` для именованных участков, экспорт Chrome trace и просмотр в [Perfetto](https://ui.perfetto.dev/). Не складываем CPU и CUDA время или время вложенных операций: смотрим self CUDA time, timeline и критический путь. Сравниваем число kernel launches, matmul/softmax/selection/reduction, casts, copies, паузы CPU→GPU, временные allocations. Nsight Compute при доступности счётчиков показывает DRAM read/write bytes, достигнутый bandwidth, occupancy и Tensor Core utilization. Профилирование не заменяет обычный тайминг. Не делаем вывод о memory-bound только из асимптотики или числа FLOPs.

### 7.4. На какие существующие эксперименты опираемся

| Источник | Что переносим в наш протокол |
|---|---|
| [FA2 paper](https://arxiv.org/abs/2307.08691) и [benchmark script](https://github.com/Dao-AILab/flash-attention/blob/main/benchmarks/benchmark_flash_attention.py) | Сравнение отдельного F/B, sweep длины/размера головы, fixed-token batch, одинаковый causal режим |
| [FA4, §5](https://arxiv.org/abs/2603.05451) | Отдельный эксперимент реализации softmax attention, fixed-token серия; результаты Blackwell не переносим на Ampere/Ada |
| [GLA, §4.2](https://arxiv.org/abs/2312.06635) | Разделение скорости token mixer и полноценной архитектуры, исследование head dim и chunkwise вычислений; crossover не предполагаем заранее |
| [GDN, Fig. 3](https://arxiv.org/abs/2412.06464) и [Mamba-2, §9.3](https://arxiv.org/abs/2405.21060) | Различие kernel throughput и training throughput целой модели; сравнение с оптимизированным FA2, а не только наивным Transformer |
| [NSA, §5](https://arxiv.org/abs/2502.11089) | Отдельное измерение forward, backward, decode с согласованной GQA и параметрами разреженности; собственная FLA версия отличается от авторской |
| [Kimi Linear, Fig. 1 и разделы efficiency](https://arxiv.org/abs/2510.26692) | Отдельные метрики decoding и cache; опубликованные model-level/hybrid speedups не приписываем отдельному KDA kernel |
| [FLA benchmarks и правила сравнения](https://github.com/fla-org/flash-linear-attention/blob/main/CONTRIBUTING.md), [FLA benchmark env](https://github.com/fla-org/flash-linear-attention/blob/main/ENVs.md) | Shape sweep, обязательная correctness gate, одинаковый workload/hardware, прогрев/autotune и замеры до/после собственной оптимизации |
| [FlashInfer MLA benchmark](https://github.com/flashinfer-ai/flashinfer/blob/main/benchmarks/bench_deepseek_mla.py), [Flash-Decoding](https://pytorch.org/blog/flash-decoding/) | Раздельный prefill/decode, явные размерности латентного cache, planning вне microbenchmark, sweep длины истории и батча |
| [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html), [Triton do_bench](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html) | CUDA synchronization, allocated vs reserved VRAM, повторные измерения |

**Материалы лекций и семинаров (по предоставленным транскриптам):**

| Занятие | Как применяем |
|---|---|
| 19.09 — вычислительная эффективность, 26.09 — аппаратное обеспечение | Различаем FLOPs, latency, throughput, объём памяти и трафик; аналитическая оценка compute/bandwidth и arithmetic intensity, проверка с учётом L1/L2/VRAM. Энергию не добавляем в обязательные метрики проекта: её нельзя достоверно получить из TDP × latency. |
| 21.09 — профилирование | Прогрев, CPU/CUDA trace, формы тензоров, self time и поиск bottleneck; конкретная процедура в §7.3. |
| 28.09 — Triton | `do_bench`, autotune и сравнение с PyTorch на одинаковых формах; компиляция до тайминга. Размер тайлов и число warps — параметры реализации, не архитектуры. |
| 17.10 — JIT/torch.compile | Раздельно cold/steady-state; optional compiled reference перед собственной kernel-оптимизацией. |
| 07.11 — LLM inference | Разделение prefill/decode, KV-cache, GQA/MQA/MLA, kernel fusion/online softmax, CUDA Graph как отдельный режим. Serving-планировщики и распределённый инференс не добавляем. |
| 14.11 — оптимизация обучения LLM, 16.11 — эффективность обучения | Различаем эквивалентные kernel-оптимизации и изменение архитектуры; backward и recomputation, FP16/BF16, отдельный этап time-to-quality. Внешний checkpointing, optimizer и gradient accumulation не включаем в текущий microbenchmark; встроенное recomputation в ядре оставляем частью алгоритма. |

Уточнения к устным объяснениям: у FlashAttention квадратичная арифметика сохраняется (линейный размер вспомогательных статистик не означает линейный общий трафик); BF16 имеет больший диапазон, а не более точную мантиссу относительно FP16. Fixed-token серия не гарантирует фиксированную peak VRAM. Эти детали сверяем с [FlashAttention paper](https://arxiv.org/abs/2205.14135) и [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html), а не используем приблизительные устные оценки как экспериментальные данные.

Материалы курса: [ИТМО 2026](https://github.com/On-Point-RND/Efficient-Models-course-ITMO-2026/blob/main/readme.md) (профилировка, Triton, эффективные трансформеры, LLM inference), [ИТМО 2025](https://github.com/On-Point-RND/Efficient-Models-course-ITMO-2025) (материалы по LLM inference), [репозитории воспроизведения HW2](https://github.com/On-Point-RND/Efficient-Models-course-ITMO-2026/blob/main/hw2_reproductions.md). В работах по [Sparse Attention as Compact Kernel Regression: пример 1](https://github.com/kostkornilov/hw2) и [пример 2](https://github.com/EgorProkopov/EfficientNN/tree/master/Lab2) полезны раздельные скрипты проверки и запуска, сохранение конфигураций и метрик, сопоставимый бюджет экспериментов. Это примеры организации воспроизводимого исследования качества, не готовые результаты для наших GPU/архитектур.

## 8. Проверка численной корректности

Проверка — обязательное условие публикации замеров. **Эквивалентность проверяем между реализациями одного алгоритма**, а не между Full Attention и GDN/KDA/Mamba-2. Случайные веса и близость их выходов не являются метрикой качества.

### 8.1. Что сравниваем

| Архитектура | Reference и проверки |
|---|---|
| Full / GQA / MQA | FP32/FP64 eager softmax с causal mask; сравнение FA2, FA4, SDPA; корректное соответствие групп Q и K/V |
| SWA | Dense eager с точной локальной маской; позиции на границе окна и после вытеснения cache |
| MLA | Одинаковые веса и входы в expanded и absorbed формулировках; output после соответствующей value/output-проекции, а также compressed cache и scale |
| NSA | Тесты FLA плюс малый dense reference для трёх ветвей с тем же pooling/selection/gates. Сначала фиксированные индексы, затем полный selection; исключаем утечку будущих токенов. При top-k ties допускаем эквивалентные варианты выбора либо используем входы без ties |
| Linear Attention | FP32 recurrent reference; выход, `S` и `z`, сохранение normalization при chunk → recurrent |
| GLA | `naive_recurrent_gla`, одинаковые log-decay и initial state |
| GDN | `naive_recurrent_gated_delta_rule` / `naive_chunk_gated_delta_rule`, нормализация Q/K, decay, beta, state |
| KDA | `naive_recurrent_kda` / `naive_chunk_kda`, поканальный decay, beta, state |
| Mamba-2 | `ssd_minimal` / FP32 последовательное обновление с теми же дискретизированными параметрами, проверка SSD final state и `step` |

### 8.2. Набор тестов

- **Forward:** одинаковые входы и начальное состояние, сравниваем все элементы выхода, выходные формы, dtype, состояние (с учётом допустимых преобразований layout). У reference используем FP32/FP64 вычисления на значениях, уже округлённых до проверяемого входного dtype; отключаем TF32 в oracle.
- **Backward:** один и тот же `dO`, сравниваем градиенты по всем дифференцируемым входам (Q/K/V, gates/SSM-параметрам и initial state, если он дифференцируем в данном API); на layer-level — также по весам. Отдельно проверяем, что нет неожиданных `None`, NaN или Inf. Для NSA дискретный top-k не дифференцируем; проверяем backward при той же selection и поддерживаемых непрерывных путях.
- **Causality:** изменяем будущие токены и проверяем, что выходы предыдущих позиций не меняются; для SWA проверяем исключение ключей вне окна. В decode с одним токеном сверяем позицию и правильность маски относительно cache.
- **Prefill → decode:** считаем `T_prefill=128` (и длину, не кратную чанку), затем 1 и 16–32 последовательных новых токена с cache. Сравниваем их выходы с causal forward по объединённой последовательности и/или последовательным reference. Сверяем final state, offset, длину cache, обработку полного и неполного окна. Для MLA сравниваем после приведения результатов к одной формулировке.
- **Формы:** `B=1,2`, `T=1,63,64,65,127,128,129,257`, допустимые `D=32,64,128`, разные группы голов, границы chunk/block/window. Проверяем нулевое и ненулевое initial state, где поддерживается. Для padding-required reference корректно маскируем дополнительные токены или выбираем точную поддерживаемую форму; padded токены не должны менять состояние. Неподдерживаемые размеры — ожидаемый skip/ошибка, не ложный провал корректности.
- **Устойчивость:** 3 seed (42, 43, 44), нулевые и умеренно большие входы, гейты около границ валидного диапазона. Для тестов невалидных slots используем разные конечные sentinel-значения; NaN-poisoning — только отдельный диагностический тест, когда API гарантирует игнорирование NaN в masked positions. Некоторые корректные матмулы могут распространить NaN даже из замаскированных значений. Перед массовыми замерами — smoke на каждой новой форме/backend/dtype. Для каждого backend/dtype дополнительно проверяем длинные точки (например, 4096, 16384, 65536, где доступны): для dense attention проверяем несколько query-позиций относительно всей валидной истории без материализации T² в oracle; для recurrent — chunk vs FP32 reference/пошаговый state, особенно нормализованную Linear Attention. В decode проверяем не только один вызов, но и цепочку 32 шагов после длинного prefill, в том числе обновление `z` и корректное изменение offsets. При слишком дорогом oracle выполняем выборочные проверки с обозначением ограничения. Выходы, состояния и градиенты проверяем отдельно: малый residual не оправдывает неправильное состояние. Для конечных малых форм возможен полноценный autograd reference. Проверяем граничные длины NSA при `T < block_size×block_counts` и при неполных блоках.

### 8.3. Критерий прохождения

Основные метрики ошибки:

- `relative_RMS = ||actual-ref||₂ / max(||ref||₂, eps)` (устойчивее покомпонентной относительной ошибки около нулей);
- `max_abs_error = max(abs(actual-ref))`, дополнительно `max_abs_error / max(max(abs(ref)), eps)`;
- проверка всех значений на finite, соответствие форм и семантические тесты выше.

Стартовые допуски для контролируемых случайных входов (фиксируем окончательно после первичного smoke test):

| Input dtype | Relative RMS, output/state | Relative RMS, gradients |
|---|---:|---:|
| FP32 (если поддерживается) | ≤ 1e-4 | ≤ 1e-3 |
| FP16 | ≤ 1e-2 | ≤ 2e-2 |
| BF16 | ≤ 2e-2 | ≤ 5e-2 |

Дополнительно проверяем нормированную максимальную ошибку (начальные пороги: FP32 `1e-3`, FP16 `0.05`, BF16 `0.1`) и абсолютные ошибки на близком к нулю reference. Для почти нулевых тензоров задаём отдельный абсолютный допуск по масштабу операции и тестам авторов, а не делим на произвольный `eps`. Считаем ошибки в FP32/FP64 без переполнения нормы; фиксируем допуски до замеров. Порог относительной ошибки относится к конкретному output/градиенту/state, не к средней по разным типам тензоров. Для long-context/нестабильных редукций используем обоснованные per-op допуски по тестам авторов и высокоточной reference; утверждаем их до массовых замеров, не ослабляем порог задним числом ради получения красивых графиков. При ошибке проверяем scale, маски, dtype, layout, gate activation, cache update; численно неверные результаты помечаем `NUMERICAL_FAIL` и не используем в performance-сравнении.

**Источники тестов:** [FlashAttention attention tests](https://github.com/Dao-AILab/flash-attention/blob/main/tests/test_flash_attn.py), [FLA tests/ops](https://github.com/fla-org/flash-linear-attention/tree/main/tests/ops), [FlashInfer MLA tests](https://github.com/flashinfer-ai/flashinfer/blob/main/tests/attention/test_deepseek_mla.py), [Mamba tests](https://github.com/state-spaces/mamba/tree/main/tests).
