<script setup>
import { scaleLinear } from 'd3-scale'
import { measurements, number } from '../metrics'

const panels = [4096,8192,16384].map(length => {
  const values = ['full_mha','gdn'].map(arch => {
    const row = measurements.find(r => r.architecture === arch && r.mode === 'forward_backward'
      && r.series === 'A' && +r.length === length && +r.B === 1)
    return [row.latency_p10_ms,row.latency_p50_ms,row.latency_p90_ms].map(Number)
  })
  return {length, values, gap:values[0][0]-values[1][2]}
})
const x = scaleLinear([0,2.4],[200,1040])
</script>

<template>
  <section class="talk timing">
    <h1>Критерий устойчивого ускорения</h1>
    <p>Прямой и обратный проходы · A100 · батч 1 · интервалы p10–p90 и медианы в долях медианы MHA</p>
    <svg width="1450" height="497" fill="currentColor">
      <g v-for="v in [.25,.5,.75,1,1.25,1.5,1.75,2,2.25]" :key="v">
        <line :x1="x(v)" :x2="x(v)" y1="68" y2="454" :stroke="v === 1 ? '#161d2a':'#c9ceca'" stroke-dasharray="4 5"/>
        <text :x="x(v)" y="48" text-anchor="middle">{{ String(v).replace('.',',') }}</text>
      </g>
      <text x="1135" y="48" text-anchor="middle">p10–p90, мс</text>
      <text x="1367" y="48" text-anchor="middle">Δ, мс</text>
      <g v-for="(p,j) in panels" :key="p.length" :transform="'translate(0,'+(110+134*j)+')'">
        <text x="0" y="33" font-weight="900">{{ p.length/1024 }}K</text>
        <g v-for="(row,i) in p.values" :key="i" :transform="'translate(0,'+i*49+')'" :fill="i ? '#2353ca':'#161d2a'">
          <text x="109" y="9" font-weight="900">{{ i ? 'GDN':'MHA' }}</text>
          <line x1="200" x2="1040" stroke="#d4d7d4"/>
          <line :x1="x(row[0]/p.values[0][1])" :x2="x(row[2]/p.values[0][1])" stroke-width="16" :stroke="i ? '#8aaafe':'#889099'"/>
          <circle :cx="x(row[1]/p.values[0][1])" r="6"/>
          <text x="1135" y="9" text-anchor="middle">{{ number(row[0],3) }}–{{ number(row[2],3) }}</text>
        </g>
        <text x="1367" y="35" text-anchor="middle" :fill="p.gap>0 ? '#2353ca':'#161d2a'" font-weight="900">{{ number(p.gap,3) }}</text>
      </g>
    </svg>
    <p class="tech-end">Δ = p10(MHA) − p90(GDN). На 8K разность впервые положительна и остаётся такой на 16K. Порог на сетке равен 8K. Точная точка пересечения неизвестна.</p>
  </section>
</template>

<style>
.timing svg { font-size:26px; display:block; margin:15px 0 }
</style>
