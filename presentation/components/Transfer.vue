<script setup>
import { scaleLinear, scaleLog } from 'd3-scale'
import { line } from 'd3-shape'
import { results, spread } from '../recall'
defineProps({ step: Number })

const far = results('Linear','tail').at(-1)
const dense = results('Linear','capacity').find(r => r.pairs === 16)
const series = [['MHA', '#161d2a', '5 5'], ['GDN', '#2353ca', 'none'], ['KDA', '#933e70', '15 7']]
const panels = [
  ['MQAR', '4 запроса в конце', 'tail', 2048, [64,128,256,512,1024,2048]],
  ['Overwrite', 'Перезапись в начале', 'paired', 257, [65,129,257,513,1025,2049]],
  ['Selective Copying', '16 токенов для копирования', 'uniform', 2048, [256,512,1024,2048]],
].map(([title, detail, condition, length, ticks]) => {
  const x = scaleLog([ticks[0], ticks.at(-1)], [50, 424])
  const curves = series.map(([model, color, dash]) => {
    const data = results(model, condition)
    return { model, color, dash, data, selected: data.find(r => r.length === length) }
  })
  return { title, detail, length, ticks, x, curves }
})
const y = scaleLinear([0, 100], [238, 18])
const path = x => line().x(r => x(r.length)).y(r => y(r.mean))
</script>

<template>
  <section class="talk transfer">
    <h1>Дальность и ёмкость памяти</h1>
    <p>Точность без дообучения, % · среднее ± стандартное отклонение по трём запускам</p>
    <div class="panels">
      <div v-for="(p, i) in panels" :key="p.title" :class="{ current: step === i }">
        <h2>{{ p.title }}</h2>{{ p.detail }}
        <svg width="458" height="285" viewBox="0 0 458 318" fill="currentColor">
          <g v-for="v in [0,25,50,75,100]" :key="v" :transform="'translate(0,' + y(v) + ')'">
            <line x1="50" x2="424" stroke="#c9ceca"/>
            <text x="40" y="7" text-anchor="end">{{ v }}</text>
          </g>
          <text v-for="v in p.ticks" :key="v" :x="p.x(v)" y="268" text-anchor="middle">{{ v }}</text>
          <text x="237" y="305" text-anchor="middle">Длина, токены</text>
          <line :x1="p.x(p.length)" :x2="p.x(p.length)" y1="18" y2="238" stroke="#828b98" stroke-dasharray="3 4"/>
          <g v-for="c in p.curves" :key="c.model" :stroke="c.color">
            <path :d="path(p.x)(c.data)" fill="none" stroke-width="4" :stroke-dasharray="c.dash"/>
            <circle v-for="r in c.data" :key="r.length" :cx="p.x(r.length)" :cy="y(r.mean)"
              :r="r === c.selected ? 6 : 3.5" :fill="c.color"/>
          </g>
        </svg>
        <strong>При T = {{ p.length }}</strong>
        <div v-for="c in p.curves" :key="c.model" class="scoreline">
          <svg width="54" height="10"><line x2="54" y1="5" y2="5" :stroke="c.color" stroke-width="4" :stroke-dasharray="c.dash"/></svg>
          <strong :style="{color:c.color}">{{ c.model }}</strong>{{ spread(c.selected) }}
        </div>
      </div>
    </div>
    <p class="load-comparison"><strong>Linear на MQAR</strong>4 пары на 2 048 токенах дают {{ spread(far) }}%. При 16 парах на 64 токенах остаётся {{ spread(dense) }}%.</p>
  </section>
</template>

<style>
.panels { display:flex; justify-content:space-between; margin-top:28px; font-size:26px }
.panels > div { transition:border-color .4s; border-top:3px solid var(--line); padding-top:13px }
.panels .current { border-color:var(--accent) }
.panels .current path { animation:draw-series .6s ease-out }
.panels .current circle[r="6"] { animation:point-focus .6s ease-out }
@keyframes point-focus { 40% { r:10px } }
.panels .current h2 { color:var(--accent) }
.panels > div > svg { font-size:22px; display:block; margin:6px 0 }
.scoreline { display:flex; align-items:center; gap:16px; height:40px; border-top:1px solid var(--line) }
.scoreline strong { margin-right:auto }
.panels > div > strong { display:block; margin-bottom:8px }
.talk .load-comparison { margin-top:23px; font-size:26px }
.load-comparison strong { color:var(--accent); margin-right:22px }
</style>
