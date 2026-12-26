<script setup>
import { models, number, series } from '../metrics'
const rows = models.map(name => {
  const [fb,prefill,decode] = ['forward_backward','prefill','decode'].map(mode=>series(name,mode).at(-1))
  return {name, metrics:[fb.ms,prefill.ms,decode.ms,fb.peak,prefill.state]}
})
const min = rows[0].metrics.map((_,i)=>Math.min(...rows.map(r=>r.metrics[i])))
const size = kib => kib < 1024 ? kib+' KiB' : kib/1024+' MiB'
</script>

<template>
  <section class="talk performance">
    <h1>Все десять слоёв на 64K</h1>
    <p>Один слой на A100 · батч 1 · 16 голов · медиана времени в мс · минимумы в столбцах выделены синим</p>
    <div class="all-times">
      <div><strong>Слой</strong><strong>F+B</strong><strong>Prefill</strong><strong>Decode</strong><strong>Пик F+B, GiB</strong><strong>Состояние</strong></div>
      <div v-for="row in rows" :key="row.name">
        <strong>{{ row.name }}</strong>
        <span v-for="(val,i) in row.metrics" :key="i" :class="{minimum:val === min[i]}">
          {{ i === 4 ? size(val) : number(val,i===2 ? 3 : 2) }}
        </span>
      </div>
    </div>
    <p>F+B включает прямой и обратный проходы. Decode добавляет один токен к истории из 65 536 токенов. Состояние после prefill учитываем отдельно от пика выделенной памяти PyTorch.</p>
  </section>
</template>

<style>
.all-times { margin:33px 0 28px }
.all-times > div { display:grid; grid-template-columns:1fr repeat(3,1.1fr) repeat(2,1.5fr); text-align:right; align-items:center; height:47px; border-bottom:1px solid var(--line) }
.all-times strong:first-child { text-align:left }
.all-times .minimum { color:var(--accent); font-weight:900 }
</style>
