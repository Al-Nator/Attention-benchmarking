<script setup>
import { computed, ref, watch } from 'vue'
import { crossover, number, series, models } from '../metrics'
import ScalingPlot from './ScalingPlot.vue'

const props = defineProps({ step: Number })
const hover = ref(null)
watch(() => props.step, () => { hover.value = null })
const rows = models.map(name => {
  const data = series(name, 'forward_backward')
  return { name, data, last: data.at(-1), win: crossover(name, 'forward_backward', 1) }
})
const mha = rows[0]
const featured = computed(() => rows.find(r => r.name === ['GDN','SWA'][props.step]))
const chart = computed(() => {
  const selected = hover.value ? [hover.value] : featured.value ? [featured.value.name] : ['GDN','SWA']
  return rows.filter(r => r === mha || selected.includes(r.name)).map(r => ({
    ...r, color:r === mha ? '#161d2a' : r.name === 'SWA' ? '#007263' : '#2353ca',
    dash: r.name === 'SWA' ? '14 6' : '', mark:r !== mha && r.win !== 'нет' ? r.win : null,
  }))
})
</script>

<template>
  <section class="talk layer-speed">
    <h1>Время прямого и обратного проходов</h1>
    <p>Один слой на A100 · батч 1 · 16 голов · окно SWA 512</p>
    <div class="speed-layout">
      <div>
        <h2>Медианное время, мс</h2>
        <ScalingPlot labels :curves="chart" :ticks="[1,4,16,64,256,512]" :width="855" :height="463"/>
      </div>
      <div v-if="featured" :key="featured.name" class="key-speed appear" :class="{windowed:step===1}">
        <h2>{{ featured.name }} на 64K</h2>
        <strong>{{ number(featured.last.speed) }}×</strong>
        <p>быстрее MHA</p>
        <div v-for="r in [mha, featured]" :key="r.name" class="speed-bar">
          <span>{{ r.name }}</span><div :style="{width:100*r.last.ms/mha.last.ms+'%'}"/>{{ number(r.last.ms) }} мс
        </div>
      </div>
      <div v-else class="appear">
        <div class="speed-row heading"><span>Слой</span><span>мс на 64K</span><span>К MHA</span><span>Порог</span></div>
        <div v-for="r in rows" :key="r.name" class="speed-row" @mouseenter="hover = r.name" @mouseleave="hover = null"
          :style="{color:chart.find(c=>c.name === r.name)?.color || '#596777'}">
          <strong>{{ r.name }}</strong><span>{{ number(r.last.ms) }}</span>
          <span>{{ number(r.last.speed) }}×</span><span>{{ r === mha ? 'база' : r.win }}</span>
        </div>
      </div>
    </div>
    <p class="finding appear" :key="step">{{ [
      'На 4K GDN медленнее MHA более чем вдвое. Устойчивый выигрыш начинается с 8K.',
      'Окно в 512 токенов даёт SWA устойчивый выигрыш с 4K. На 2K быстрее MHA.',
      'На 64K SWA обгоняет MHA в 15,88 раза, GDN в 6,58 раза. На 2K у MHA самая низкая медиана.',
    ][step] }}</p>
    <p class="criterion">Порогом считаем первую из двух соседних длин, на которых p90 слоя ниже p10 MHA.</p>
  </section>
</template>

<style>
.speed-layout { display:grid; grid-template-columns:855px 1fr; gap:48px; margin:40px 0 29px }
.speed-layout h2 { font-size:30px; margin-bottom:13px }
.speed-row { display:grid; grid-template-columns:1fr 1.2fr 1fr .85fr; font-size:25px; height:46px; border-bottom:1px solid var(--line); align-items:center; text-align:right }
.speed-row :first-child { text-align:left }
.speed-row.heading { font-size:22px; font-weight:900 }
.talk .finding { font-size:32px; font-weight:900; letter-spacing:-.025em }
.talk .criterion { font-size:24px; margin-top:16px }
.key-speed { padding:37px 0 0 26px; --series:var(--accent) }
.key-speed.windowed { --series:#007263 }
.key-speed strong { display:block; font-size:136px; line-height:1.04; color:var(--series); margin:28px 0 8px }
.key-speed p { font-size:42px; margin-bottom:42px }
.speed-bar { display:grid; grid-template-columns:72px 1fr 133px; gap:12px; align-items:center; height:53px; font-size:25px; text-align:right }
.speed-bar span { text-align:left }
.speed-bar div { height:18px; background:currentColor; transform-origin:left; animation:grow .6s ease-out }
.speed-bar:last-child { color:var(--series) }
@keyframes grow { from { transform:scaleX(0) } }
</style>
