<script setup>
import { range } from 'd3-array'
import { scaleLinear } from 'd3-scale'
import { area } from 'd3-shape'

// At T=256, the 8th token has 7 predecessors and 8 successors among 239 slots.
function choose(n,k) {
  let value = 1
  for (let i=1; i<=k; i++) value *= (n-i+1)/i
  return value
}
const x = scaleLinear([0,238], [54,642])
const y = scaleLinear([0,.06], [192,14])
const curve = area().x((_,i) => x(i+7)).y0(y(0)).y1(p => y(p))
const slots = range(7,231)
const mad = slots.map(i => choose(223,i-7) / 2**223)
const uniform = slots.map(i => choose(i,7)*choose(238-i,8)/choose(239,16))
</script>

<template>
  <svg width="655" height="255" class="position-plot" fill="currentColor" role="img"
    aria-label="Распределение позиции восьмого токена при длине 256">
    <g v-for="tick in [0,2,4,6]" :key="tick" :transform="'translate(0,'+y(tick/100)+')'">
      <text x="44" y="6" text-anchor="end">{{ tick }}%</text><line x1="54" x2="642" stroke="#c9ceca"/>
    </g>
    <path :d="curve(uniform)" stroke="#161d2a" fill="#161d2a" fill-opacity=".09" stroke-width="3"/>
    <path :d="curve(mad)" stroke="#2353ca" fill="#2353ca" fill-opacity=".18" stroke-width="4"/>
    <text x="171" y="115" font-weight="900">Uniform</text>
    <text x="394" y="47" fill="#2353ca" font-weight="900">MAD</text>
    <text v-for="i in [0,40,80,120,160,200,238]" :key="i" :x="x(i)" y="217" text-anchor="middle">{{ i }}</text>
    <text x="342" y="250" text-anchor="middle">Позиция восьмого токена при T = 256</text>
  </svg>
</template>

<style>
.position-plot { font-size:22px; overflow:visible }
.position-plot path { animation:grow .55s ease-out; transform-origin:center }
</style>
