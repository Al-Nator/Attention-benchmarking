<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { range } from 'd3-array'
import { gsap } from 'gsap'

const props = defineProps({ kind: String, size: Number })
const grid = ref(null)
const side = computed(() => props.kind === 'state' ? 8 : props.size)
const offset = computed(() => 5 * (24 - side.value))
const cells = computed(() => {
  const { kind } = props
  return range(side.value).flatMap(row => range(side.value).map(col => {
    const distance = row - col
    const visible = kind === 'state' || distance >= 0 && (kind !== 'window' || distance < 4)
    return { row, col, visible, band: kind === 'cover' && distance >= 4 }
  }))
})

function reveal(start = 0) {
  if (!grid.value || matchMedia('(prefers-reduced-motion: reduce)').matches) return
  const dots = [...grid.value.children].filter(dot => +dot.dataset.row >= start)
  if (dots.length) gsap.fromTo(dots, { opacity: 0 }, {
    opacity: 1, duration: .28, ease: 'power2.out', overwrite: true,
    stagger: (_, dot) => (+dot.dataset.row - start) * (props.kind === 'cover' ? .027 : .019),
  })
}
onMounted(() => reveal())
watch(() => props.size, (next, prev) => {
  if (next > prev && props.kind !== 'state') reveal(prev)
}, { flush: 'post' })
</script>

<template>
  <svg ref="grid" viewBox="0 0 240 240" :style="{ transform: `translate(${offset}px, ${offset}px)` }" aria-hidden="true">
    <rect v-for="cell in cells" :key="cell.row * 24 + cell.col" :data-row="cell.row"
      :x="10 * cell.col + (cell.visible ? 0.6 : 4)" :y="10 * cell.row + (cell.visible ? 0.6 : 4)"
      :width="cell.visible ? 8.8 : 2" :height="cell.visible ? 8.8 : 2"
      :fill="!cell.visible ? '#c9ceca' : cell.band ? '#b9cbf4' : '#2353ca'" />
  </svg>
</template>
