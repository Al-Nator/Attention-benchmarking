<script setup>
import katex from 'katex'
import { computed } from 'vue'
import { crossover, series } from '../metrics.js'
import ScalingPlot from './ScalingPlot.vue'

const props = defineProps({ step: Number })
const batch = computed(() => [1, 4, 16][props.step])
const decodeTicks = {
  1: [.4, .5, .65, .8, 1, 1.25],
  4: [.25, .5, 1, 2, 4],
  16: [.25, .5, 1, 2, 4, 8, 16],
}
const costs = ['O(T^2d)', 'O(Ld)'].map(t => katex.renderToString(t))
const plots = [
  { title: 'Prefill', mode: 'prefill', ticks: [.25, 1, 4, 16, 64] },
  { title: 'Decode', mode: 'decode' },
]
function curves(mode) {
  return [
    { name: 'MHA', color: '#161d2a' },
    { name: 'GQA', color: '#45697d', dash: '12 6' },
    { name: 'GDN', color: '#2353ca' },
  ].map(c => ({ ...c, data: series(c.name, mode, batch.value) }))
}
const charts = computed(() => plots.map(p => ({ ...p, curves: curves(p.mode) })))
const observations = [
  'На 64K GDN быстрее MHA в 6,77 раза на prefill и в 1,16 раза на одном токене. Второй выигрыш не подтвердился на двух длинах.',
  'При батче 4 GQA обгоняет MHA в decode с 8K, а GDN с 16K.',
  'При батче 16 порог GQA снижается до 2K. Кружок на 64K отмечает нестабильный замер GDN.',
]
</script>

<template>
  <section class="talk inference">
    <h1>Prefill и decode при разных батчах</h1>
    <p>Медиана на A100, мс · сложность полного внимания на одну голову без проекций</p>
    <strong class="batch-value appear" :key="step">B = {{ batch }}</strong>
    <div class="dual-plots">
      <div v-for="(chart,i) in charts" :key="chart.mode">
        <h2>{{ chart.title }} <span v-html="costs[i]"/></h2>
        <ScalingPlot morph :curves="chart.curves" :ticks="chart.ticks || decodeTicks[batch]" labels
          :max-length="chart.curves[0].data.at(-1).length" :width="704" :height="336" />
      </div>
    </div>
    <div class="decode-summary">
      <div>
        <h2>Порог выигрыша в decode</h2>
        <p class="appear" :key="step">{{ observations[step] }}</p>
      </div>
      <div class="thresholds">
        <div v-for="b in [0,1,4,16,32]" :key="b" :class="{ current: b === batch }">
          <b>{{ b ? 'B = ' + b : 'К MHA' }}</b>
          <span v-for="name in ['GQA','SWA','GDN']" :key="name">{{ b ? crossover(name, 'decode', b) : name }}</span>
        </div>
      </div>
    </div>
  </section>
</template>

<style>
.batch-value { position: absolute; top: 65px; right: 74px; font-size: 60px; color: var(--accent) }
.dual-plots h2 > span { color:var(--accent); margin-left:14px; font-size:27px }
.dual-plots, .decode-summary { display: grid; grid-template-columns: 1fr 1fr; gap: 44px; margin-top: 31px }
.dual-plots h2, .decode-summary h2 { font-size: 32px; margin-bottom: 10px }
.decode-summary { margin-top: 22px }
.decode-summary p { margin-top: 16px; max-width: 650px }
.thresholds { display: grid; grid-template-columns: repeat(5, 1fr); font-size: 25px }
.thresholds > div { display: grid; text-align: right }
.thresholds > div:first-child { text-align: left; font-weight: 900 }
.thresholds b, .thresholds span { padding: 5px 0; border-top: 1px solid var(--line) }
.thresholds .current { font-weight: 900; color: var(--accent) }
</style>
