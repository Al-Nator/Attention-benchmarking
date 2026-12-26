<script setup>
import { gsap } from 'gsap'
import { computed, shallowRef, watch } from 'vue'
import { scaleLog } from 'd3-scale'
import { line } from 'd3-shape'
import { tokens } from '../metrics.js'

const props = defineProps({
  curves: Array, ticks: Array, width: Number, height: Number,
  maxLength: { type: Number, default: 65536 },
  morph: Boolean, labels: Boolean, state: Boolean,
})
const right = computed(() => props.width - (props.labels ? 145 : 37))
const bottom = computed(() => props.height - 89)
const x = computed(() => scaleLog([128, props.maxLength], [props.state ? 110 : 79, right.value]))
const y = computed(() => scaleLog([props.ticks[0], props.ticks.at(-1)], [bottom.value, 20]))
const lengths = computed(() => [128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
  .filter(n => n <= props.maxLength && !(props.width < 750 && n === 1024)))
function tickLabel(value) {
  if (!props.state) return String(value).replace('.', ',')
  return value >= 1024 ? value / 1024 + ' MiB' : value + ' KiB'
}

// Separate endpoint labels in screen space without changing the measured positions.
const lines = computed(() => {
  const draw = line().x(p => p.x).y(p => p.y)
  const paths = props.curves.map(curve => {
    const points = curve.data.map(p => ({
      x: x.value(p.length), y: y.value(props.state ? p.state : p.ms), stable: props.state || p.stable,
    }))
    const win = curve.mark && points.find((_, i) => tokens(curve.data[i].length) === curve.mark)
    return { ...curve, points, path: draw(points), end: points.at(-1), labelY: points.at(-1).y, win }
  })
  const ordered = [...paths].sort((a, b) => a.labelY - b.labelY)
  let next = bottom.value + 5
  for (const curve of [...ordered].reverse()) {
    curve.labelY = Math.min(next, curve.labelY)
    next = curve.labelY - 30
  }
  // Keep the labels of near-identical curves inside the top edge.
  let top = 14
  for (const curve of ordered) {
    curve.labelY = Math.max(top, curve.labelY)
    top = curve.labelY + 30
  }
  return paths
})

// When the batch changes, interpolate only lengths measured in both runs.
const rendered = shallowRef(lines.value)
watch(lines, (next, prev, cleanup) => {
  if (!props.morph || matchMedia('(prefers-reduced-motion: reduce)').matches) {
    rendered.value = next
    return
  }
  const clock = {t:0}
  const draw = line().x(p => p.x).y(p => p.y)
  const tween = gsap.to(clock, { t:1, duration:.55, ease:'power2.inOut', onUpdate() {
    rendered.value = next.map((curve, i) => {
      const old = prev[i].points
      const points = curve.points.map((p, j) => {
        const a = old[j] || p
        return {...p, x:a.x+(p.x-a.x)*clock.t, y:a.y+(p.y-a.y)*clock.t}
      })
      return {...curve, points, path:draw(points), end:points.at(-1)}
    })
  }})
  cleanup(() => tween.kill())
})
</script>

<template>
  <svg class="scaling-chart" :viewBox="`0 0 ${width} ${height}`" :width="width" :height="height">
    <g v-for="tick in ticks" :key="tick">
      <line :x1="state ? 110 : 79" :x2="right" :y1="y(tick)" :y2="y(tick)" stroke="#c9ceca" />
      <text :x="state ? 98 : 64" :y="y(tick)+7" text-anchor="end">{{ tickLabel(tick) }}</text>
    </g>
    <text v-for="n in lengths" :key="n" :x="x(n)" :y="bottom+35" text-anchor="middle">{{ tokens(n) }}</text>
    <text :x="(79+right)/2" :y="height-8" text-anchor="middle">Длина контекста, токены</text>
    <g v-for="curve in rendered" :key="curve.name" class="trace">
      <g :stroke="curve.color">
        <path :d="curve.path" fill="none" :stroke-dasharray="curve.dash" stroke-width="4" />
        <circle v-for="p in curve.points" :key="p.x" :cx="p.x" :cy="p.y" :r="p.stable ? 4.5 : 6"
          :fill="p.stable ? curve.color : '#faf9f4'" :stroke-width="p.stable ? 1 : 2.5" />
      </g>
      <template v-if="labels">
        <line :x1="curve.end.x+6" :y1="curve.end.y" :x2="right+25" :y2="curve.labelY" :stroke="curve.color" />
        <text :x="right+32" :y="curve.labelY+7" :fill="curve.color" font-weight="900">{{ curve.name }}</text>
      </template>
    </g>
    <template v-for="curve in rendered" :key="curve.name + '-threshold'">
      <g v-if="curve.win" class="threshold-point" :color="curve.color" :transform="`translate(${curve.win.x} ${curve.win.y})`">
        <line :y1="-Math.min(155,curve.win.y-44)" y2="-11" stroke="currentColor" stroke-dasharray="4 4" stroke-width="2" />
        <circle r="10" stroke="currentColor" stroke-width="3" fill="none" />
        <text :y="-Math.min(165,curve.win.y-34)" text-anchor="middle" fill="currentColor" font-weight="900">{{ curve.name }} · {{ curve.mark }}</text>
      </g>
    </template>
  </svg>
</template>

<style>
.scaling-chart { display: block; font-size: 22px; fill: var(--ink); overflow: visible }
.trace { animation: draw-series .65s ease-out }
@keyframes draw-series { from { clip-path: inset(0 100% 0 0) } to { clip-path: inset(0) } }
.threshold-point { animation: highlight .4s ease-out }
@keyframes highlight { from { opacity: 0 } }
@media (prefers-reduced-motion: reduce) { .trace, .threshold-point { transition: none; animation: none } }
</style>
