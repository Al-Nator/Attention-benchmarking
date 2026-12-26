<script setup>
import { scaleLinear } from 'd3-scale'
import { models, number } from '../metrics'
import { scores, spread } from '../recall'
defineProps({ step: Number })
const lastValue = scores.find(r => r.task === 'overwrite').baseline
const tasks = ['mqar', 'overwrite', 'selective_copying']
const rows = [...models, 'GLA + Conv'].map(model => ({
  model, cells: tasks.map(task => scores.find(r => r.model === model && r.task === task)),
}))
const shade = scaleLinear([0, 100], ['#faf9f4', '#c4d6ff'])
</script>

<template>
  <section class="talk quality">
    <h1>Точность на тестовых данных</h1>
    <p>Доля верных токенов ответа, %. Среднее ± стандартное отклонение по трём запускам.</p>
    <div class="quality-grid">
      <div>
        <div class="qrow"><strong>Слой</strong><strong>MQAR</strong><strong>Overwrite</strong><strong>Selective Copying</strong></div>
        <div v-for="{ model, cells } in rows" :key="model" class="qrow">
          <strong>{{ model }}</strong>
          <span v-for="(cell, i) in cells" :key="i" :style="{ background: cell && shade(cell.mean) }"
            :class="{ focus: cell && (step === 0 ? i === 0 && model === 'GLA' : step === 1 ? i === 1 && ['KDA','GDN'].includes(model) : model.startsWith('GLA') && i < 2) }">
            {{ cell ? spread(cell) : 'нет замера' }}
          </span>
        </div>
      </div>
      <div class="remarks">
        <div><h2>MQAR</h2>У 9 из 10 основных моделей точность выше 95%. У GLA всего 15,5%.</div>
        <div v-if="step >= 1" class="appear"><h2>Overwrite</h2>MHA даёт 12,92%. Если всегда брать последнее значение без учёта ключа, получим <strong>{{ number(lastValue) }}%</strong>. У GDN и KDA 100%.</div>
        <div v-if="step >= 2" class="appear"><h2>GLA со свёрткой</h2>Со свёрткой ширины 4 точность выше 99% на обеих задачах.</div>
      </div>
    </div>
  </section>
</template>

<style>
.quality-grid { display:grid; grid-template-columns:935px 1fr; gap:58px; margin-top:37px }
.qrow { display:grid; grid-template-columns:165px repeat(3,1fr); height:50px; font-size:25px; align-items:stretch; text-align:center }
.qrow > * { line-height:48px; margin:1px }
.qrow > :first-child { text-align:left }
.qrow + .qrow > strong { border-top:1px solid var(--line) }
.qrow .focus { background:var(--accent) !important; color:white }
.remarks > div { margin:12px 0 25px }
.remarks h2 { color:var(--accent); margin-bottom:10px }
</style>
