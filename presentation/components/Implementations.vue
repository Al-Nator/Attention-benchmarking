<script setup>
const rows = [
  ['MHA, GQA, MQA, SWA', 'FlashAttention-2', 'Ключи и значения в BF16. На 16 голов запросов приходится 16, 4, 1 и 4 KV-головы. В SWA храним последние 512 токенов.', 'attention'],
  ['MLA', 'FA2 и FlashInfer', 'На токен храним 512 компонент сжатого KV и 64 компоненты ключа с RoPE в BF16. Для prefill разворачиваем KV. В decode FlashInfer читает сжатый кеш.', 'mla'],
  ['NSA', 'FLA', 'Одна KV-голова в BF16. Совмещаем сжатую историю, выбор до 16 блоков по 64 токена и окно 512. Кеш растёт с длиной.', '__init__'],
  ['Linear, GLA', 'FLA', 'Матрица каждой головы в FP32. Linear дополнительно хранит вектор нормировки в BF16. Для GLA без свёртки достаточно матрицы.', '__init__'],
  ['GDN, KDA', 'FLA', 'Матрицы в FP32 и три буфера причинных свёрток в BF16. Число компонент состояния не зависит от длины истории.', '__init__'],
]
</script>

<template>
  <section class="talk backends">
    <h1>Реализации и формат состояния</h1>
    <p>Flash Linear Attention 0.6.0 · FlashAttention-2 2.8.3 · FlashInfer 0.6.1 · PyTorch 2.9.1</p>
    <div class="backend-list">
      <div v-for="[models,backend,text,source] in rows" :key="models">
        <a :href="'https://github.com/Al-Nator/Attention-benchmarking/blob/main/src/models/'+source+'.py'" target="_blank">
          <strong>{{ models }}</strong>{{ backend }}
        </a>
        <p>{{ text }}</p>
      </div>
    </div>
    <p class="tech-end">Сравниваем слой целиком. В замер входят проекции, гейты, свёртки и работа с кешем внутри слоя. Внешние LayerNorm, остаточные связи и классификатор исключены.</p>
  </section>
</template>

<style>
.backend-list { margin-top:39px }
.backend-list > div { display:grid; grid-template-columns:408px 1fr; gap:35px; border-top:1px solid var(--line); min-height:107px; align-items:center }
.backend-list a { font-size:25px; color:inherit; border:0; text-decoration:none }
.backend-list strong { display:block; font-size:32px; color:var(--accent) }
.backend-list a:hover strong { text-decoration:underline }
.backend-list p { font-size:26px }
</style>
