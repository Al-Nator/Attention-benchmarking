<script setup>
import katex from 'katex'
const examples = [
  ['MHA', 'M_{\\rm KV}=2BLH_{kv}d\\,s', '2\\cdot 1\\cdot65\\,536\\cdot16\\cdot64\\cdot2', '256 MiB'],
  ['GQA', 'M_{\\rm KV}=2BLH_{kv}d\\,s', '2\\cdot1\\cdot65\\,536\\cdot4\\cdot64\\cdot2', '64 MiB'],
  ['KDA', 'M_S=BHd_kd_v\\,s_S', '1\\cdot16\\cdot64^2\\cdot4', '256 KiB'],
  ['Буферы KDA', 'M_{\\rm conv}=3BWd_{\\rm model}\\,s', '3\\cdot1\\cdot4\\cdot1\\,024\\cdot2', '24 KiB'],
].map(([model,rule,values,total])=>({model,rule:katex.renderToString(rule),values:katex.renderToString(values),total}))
</script>

<template>
  <section class="talk state-cost">
    <h1>Из чего складывается объём состояния</h1>
    <p>Один слой · B = 1 · L = 65 536 · размер элемента в BF16 равен 2 байтам, в FP32 равен 4 байтам</p>
    <div class="cost-rows">
      <div v-for="r in examples" :key="r.model">
        <strong>{{ r.model }}</strong><div v-html="r.rule"/><div v-html="r.values"/><strong>{{ r.total }}</strong>
      </div>
    </div>
    <p>Множитель 2 в KV-кеше учитывает ключи и значения. Для KDA храним 16 матриц в FP32 и три буфера свёрток ширины W = 4 в BF16.</p>
    <p class="tech-end">На 64K получаем 262 144 KiB для MHA и 280 KiB для KDA. Отношение составляет 936,23. Временные буферы вычислений в этот расчёт не входят.</p>
  </section>
</template>

<style>
.cost-rows { margin:49px 0 33px }
.cost-rows > div { display:grid; grid-template-columns:275px 423px 1fr auto; height:95px; align-items:center; border-bottom:1px solid var(--line) }
.cost-rows strong { font-size:36px }
.cost-rows strong:last-child { color:var(--accent) }
.state-cost .tech-end { margin-top:30px }
</style>
