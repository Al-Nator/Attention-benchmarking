# Архитектуры и реализации для бенчмаркинга

## 1. Full Attention — MHA / GQA

- **Зачем:** основной baseline для сравнения скорости, качества и памяти; MHA и GQA позволяют отдельно оценить влияние числа KV-голов.
- **Ключевые идеи:** causal softmax attention по всей доступной истории; квадратичная вычислительная сложность по длине последовательности при prefill и линейно растущий KV-cache. В MHA каждой query-голове соответствуют свои K/V, в GQA несколько query-голов разделяют K/V. FlashAttention сохраняет математический алгоритм, но использует tiling, online softmax и fusion, избегая материализации полной матрицы внимания.
- **Где используется:** MHA — [GPT-2](https://huggingface.co/docs/transformers/model_doc/gpt2), Llama 1; GQA — [Llama 3](https://huggingface.co/docs/transformers/model_doc/llama), [Qwen3](https://huggingface.co/docs/transformers/model_doc/qwen3), [Nemotron 3 Nano](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4) (в гибриде с Mamba-2).
- **Статьи:** [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691), [FlashAttention-4](https://arxiv.org/abs/2603.05451).
- **Наивная реализация (корректность; замер — в части 3):** PyTorch eager (`matmul → causal mask → softmax → matmul`), [FlashAttention `attention_ref`](https://github.com/Dao-AILab/flash-attention/blob/main/tests/test_flash_attn.py). Для GQA — тот же reference с группировкой голов; в KV-cache хранить исходное число KV-голов, не их повторённые копии.
- **Оптимизированная реализация:** [FlashAttention-2](https://github.com/Dao-AILab/flash-attention) — `flash_attn_func` для forward/backward, `flash_attn_with_kvcache` для decode; [FlashAttention-4 (CuTe DSL)](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute) — `flash_attn.cute.flash_attn_func`, замеряем forward на SM80/SM89 (совместимость конкретной версии проверяем, основные оптимизации статьи ориентированы на Blackwell); [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) — отдельный оптимизированный baseline с фиксацией backend. В основном layer-level эксперименте участвует FA2; сравнение FA2 с FA4 и SDPA — kernel-level, третья часть. FA2/FA4/SDPA не требуют отдельного обучения модели.

## 2. Sliding Window Attention (SWA)

- **Зачем:** baseline статически разреженного внимания; показывает выигрыш ограничения контекста без обучения индексатора или рекуррентного сжатия.
- **Ключевые идеи:** каждый токен обращается только к последним W токенам (включая себя); вычислительная сложность prefill — O(T·W), память KV-cache — O(W), если действительно удалять устаревшие K/V. Между слоями эффективное рецептивное поле расширяется.
- **Где используется:** [Mistral 7B v0.1](https://arxiv.org/abs/2310.06825), [Gemma 4](https://huggingface.co/docs/transformers/model_doc/gemma4), [GPT-OSS](https://huggingface.co/docs/transformers/model_doc/gpt_oss) (локальные и глобальные слои).
- **Статьи:** [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150), [Mistral 7B](https://arxiv.org/abs/2310.06825), [FlashAttention-2](https://arxiv.org/abs/2307.08691).
- **Наивная реализация:** отдельный benchmark не берём; для проверки корректности — reference Full Attention с локальной causal mask.
- **Оптимизированная реализация:** [FlashAttention-2](https://github.com/Dao-AILab/flash-attention) — `flash_attn_func(..., causal=True, window_size=(W-1, 0))`; для decode — `flash_attn_with_kvcache` с тем же окном и ограниченным по размеру cache. Само задание `window_size` не сокращает физически выделенную память cache.

## 3. Multi-head Latent Attention (MLA)

- **Зачем:** альтернативный GQA способ уменьшения KV-cache с сохранением полного softmax attention; особенно важен для decoding.
- **Ключевые идеи:** K/V представляются общим низкоранговым латентным вектором; позиционная RoPE-компонента хранится отдельно. Matrix absorption переносит часть проекций из обработки истории в проекции query/output, позволяя читать сжатый cache без восстановления всех K/V. Вычисления внимания по всей истории остаются квадратичными при prefill, cache растёт линейно, но с меньшим коэффициентом.
- **Где используется:** [DeepSeek-V2](https://arxiv.org/abs/2405.04434), [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1), [MiniCPM3](https://huggingface.co/docs/transformers/model_doc/minicpm3), [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct), глобальные слои [Kimi Linear](https://huggingface.co/docs/transformers/model_doc/kimi_linear); gated MLA — в [Kimi K3](https://www.kimi.com/en/blog/kimi-k3).
- **Статьи:** [DeepSeek-V2](https://arxiv.org/abs/2405.04434), [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437).
- **Наивная реализация (корректность; замер — в части 3):** [DeepSeek-V3 `inference/model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py), класс `MLA`: режим `absorb` как PyTorch eager reference с латентным cache; режим `naive` для проверки эквивалентности с развёрнутыми K/V. Для обучения — [Hugging Face DeepSeek-V2](https://github.com/huggingface/transformers/tree/main/src/transformers/models/deepseek_v2).
- **Оптимизированная реализация:** [FLA `MultiheadLatentAttention`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/mla.py) с FlashAttention-2 для обучения/prefill; [FlashInfer MLA](https://docs.flashinfer.ai/api/attention.html#flashinfer.mla.BatchMLAPagedAttentionWrapper), [репозиторий](https://github.com/flashinfer-ai/flashinfer) — `BatchMLAPagedAttentionWrapper(backend="fa2")` для decode с matrix absorption и сжатым paged cache. Проверяем поддержку размеров и dtype на SM80/SM89; не используем развёрнутый K/V cache для оценки экономии MLA.

## 4. Native Sparse Attention (NSA)

- **Зачем:** представитель динамической разреженности; сравниваем выбор важных дальних блоков с полным вниманием и статическим SWA. Есть Triton-реализация, а в статье производительность измеряли на A100.
- **Ключевые идеи:** три ветви внимания — сжатое представление истории, top-k выбор значимых блоков по содержимому и локальное окно; обучаемые гейты объединяют результаты. Снижает число обращений к полным K/V, но хранит историю для последующего выбора; стоимость сжатия и selection учитывается в замерах.
- **Где используется:** исследовательская [NSA 27B-A3B](https://arxiv.org/abs/2502.11089). Подтверждённого использования именно NSA в известных крупных публичных LLM нет; DeepSeek-V3.2 использует другой механизм — DSA.
- **Статьи:** [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089).
- **Наивная реализация:** не берём в отдельный benchmark.
- **Оптимизированная реализация:** [FLA `NativeSparseAttention`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/nsa.py), [Triton-ядра `fla/ops/nsa`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/nsa) — `parallel_nsa`; [fla-org/native-sparse-attention](https://github.com/fla-org/native-sparse-attention). Используем полный путь с compression/selection/window, проверяем backward, cache API и ограничения группировки голов.

## 5. Kernelized Linear Attention (ELU+1)

- **Зачем:** базовый механизм линейного внимания, необходимый для оценки вклада более сложного управления памятью в GLA, GDN и KDA.
- **Ключевые идеи:** вместо softmax используются скалярные произведения feature maps `φ(q)` и `φ(k)`, где `φ(x)=ELU(x)+1`. Память накапливает внешние произведения `φ(k)⊗v` и сумму `φ(k)` для нормализации. Сложность по длине последовательности линейная; при decode состояние фиксированного размера, независимого от T.
- **Где используется:** исследовательские [Linear Transformers](https://arxiv.org/abs/2006.16236); широкое применение именно этой нормализованной ELU+1-формулировки в современных крупных LLM не подтверждено.
- **Статьи:** [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236).
- **Наивная реализация (корректность; замер — в части 3):** [FLA `linear_attn/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/linear_attn/naive.py) — PyTorch `naive_chunk_linear_attn` для последовательности и `naive_recurrent_linear_attn` для шага/проверки. Используем ELU+1 и `normalize=True` в обеих версиях; chunk-reference требует подходящих длин или padding.
- **Оптимизированная реализация:** [FLA `linear_attn`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/linear_attn) — `chunk_linear_attn`, `fused_recurrent_linear_attn`; [слой `LinearAttention`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/linear_attn.py) с `feature_map='elu'`, `do_feature_map_norm=True`.

## 6. Gated Linear Attention (GLA)

- **Зачем:** промежуточный механизм между обычным Linear Attention и delta-архитектурами. Позволяет оценить эффект управляемого забывания без delta-правила, а также проверить заявленное авторами ускорение относительно FA2.
- **Ключевые идеи:** матричное состояние обновляется как сумма нового внешнего произведения K/V и предыдущего состояния, умноженного на зависящий от входа поканальный гейт. Chunkwise-вычисления позволяют использовать Tensor Cores и параллелизм при обучении, а decode выполняется рекуррентно.
- **Где используется:** исследовательские [GLA Transformers](https://arxiv.org/abs/2312.06635); массовое использование именно этого механизма в крупных публичных LLM не подтверждено.
- **Статьи:** [Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/abs/2312.06635).
- **Наивная реализация:** отдельный benchmark не берём; [FLA `gla/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gla/naive.py) — reference для проверки корректности.
- **Оптимизированная реализация:** [FLA `gla`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gla) — `chunk_gla`, `fused_recurrent_gla`; [слой `GatedLinearAttention`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gla.py).

## 7. Gated DeltaNet (GDN)

- **Зачем:** практически используемая рекуррентная архитектура; сравнение с Linear Attention и GLA показывает вклад адресного обновления памяти в качество и стоимость вычислений.
- **Ключевые идеи:** объединяет скалярный forget gate на голову с delta-правилом: запись корректирует уже сохранённую ассоциацию по ключу, а не просто суммирует новые K/V. Состояние фиксированного размера; chunkwise-алгоритм для параллельного обучения, recurrent kernel для decode.
- **Где используется:** [Qwen3-Next](https://huggingface.co/docs/transformers/model_doc/qwen3_next), [Qwen3.5 и Qwen3.6](https://huggingface.co/docs/transformers/model_doc/qwen3_5) (гибрид GDN и глобального внимания).
- **Статьи:** [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484), [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464).
- **Наивная реализация (корректность; замер — в части 3):** [FLA `gated_delta_rule/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py) — PyTorch reference с chunkwise и recurrent вычислениями.
- **Оптимизированная реализация:** [FLA `gated_delta_rule`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/gated_delta_rule) — `chunk_gated_delta_rule` для forward/backward, `fused_recurrent_gated_delta_rule` для decode; [слой `GatedDeltaNet`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py), [авторский репозиторий](https://github.com/NVlabs/GatedDeltaNet). При layer benchmark учитываем short convolution и её cache.

## 8. Kimi Delta Attention (KDA)

- **Зачем:** развитие GDN, используемое в современных крупных LLM; позволяет проверить, оправдывает ли более гибкое управление состоянием дополнительные вычислительные затраты.
- **Ключевые идеи:** forget gate действует по отдельным каналам ключей, а не одним коэффициентом на голову; сохраняется delta-правило. Специализированное представление перехода diagonal-plus-low-rank и chunkwise-алгоритм обеспечивают параллельное обучение; память при decode фиксирована.
- **Где используется:** [Kimi Linear 48B-A3B](https://huggingface.co/docs/transformers/model_doc/kimi_linear), [Kimi K3](https://www.kimi.com/en/blog/kimi-k3), [Kimi K3.1 Pro](https://www.amd.com/en/developer/resources/technical-articles/2026/kimi-k3-1-pro-on-amd-instinct-gpus.html) (в гибридах с latent attention).
- **Статьи:** [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692).
- **Наивная реализация (корректность; замер — в части 3):** [FLA `kda/naive.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/naive.py) — PyTorch reference для chunkwise и recurrent режимов.
- **Оптимизированная реализация:** [FLA `kda`](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda) — `chunk_kda` для forward/backward и `fused_recurrent_kda` для decode; [слой `KimiDeltaAttention`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/kda.py), [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear).

## 9. Mamba-2 / Structured State Space Duality (SSD)

- **Зачем:** представитель selective state-space models (SSM), позволяющий сравнить современную альтернативу attention с линейными механизмами и классическими нелинейными RNN.
- **Ключевые идеи:** зависящие от входа параметры обновляют скрытое состояние SSM; скалярный переход на голову позволяет представить вычисление через структурированные semiseparable матрицы. SSD использует блочные матричные операции для параллельного обучения; decode обновляет фиксированное состояние SSM и short convolution.
- **Где используется:** [NVIDIA Nemotron 3 Nano](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4), [Nemotron-H и Falcon-H1](https://github.com/state-spaces/mamba/blob/main/usage.md) — гибридные модели с Mamba-2/SSM-блоками.
- **Статьи:** [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752), [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060).
- **Наивная реализация:** не берём в отдельный benchmark; [авторский минимальный SSD](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py) для изучения и проверки.
- **Оптимизированная реализация:** [state-spaces/mamba](https://github.com/state-spaces/mamba), [`Mamba2`](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py) — `forward` для обучения/prefill, `allocate_inference_cache` и `step` для decode; [Triton SSD kernels](https://github.com/state-spaces/mamba/tree/main/mamba_ssm/ops/triton).
