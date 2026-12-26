<script setup>
import { computed } from 'vue'
import katex from 'katex'
import AttentionGrid from './AttentionGrid.vue'

const props = defineProps({ step: Number })
const length = computed(() => [8, 16, 24][props.step])
const formulas = [
  ['Полное внимание', 'full', 'T^2 d', 'T d'],
  ['Скользящее окно', 'window', 'T W d', 'W d'],
  ['Линейное внимание', 'state', 'T d^2', 'd^2'],
].map(([name, kind, work, memory]) => ({
  name, kind, work: katex.renderToString('O(' + work + ')'),
  memory: katex.renderToString('O(' + memory + ')'),
}))
</script>

<template>
  <section class="talk complexity">
    <h1>Вычисления и память при росте контекста</h1>
    <p>Оценка для одной головы без учёта проекций. В примере размерность <i>d</i> = 8, ширина окна <i>W</i> = 4.</p>
    <div class="comparison">
      <div class="legend">
        <strong :key="step" class="appear">T = {{ length }}</strong>
        <span>Вычисления</span>
        <span>Состояние</span>
      </div>
      <div v-for="col in formulas" :key="col.kind" class="method">
        <h2>{{ col.name }}</h2>
        <div class="matrix" :class="col.kind"><AttentionGrid :kind="col.kind" :size="length" /></div>
        <span v-html="col.work" />
        <span v-html="col.memory" />
      </div>
    </div>
    <p class="insight">Время на GPU зависит также от параллелизма и обмена данными с памятью.</p>
  </section>
</template>
