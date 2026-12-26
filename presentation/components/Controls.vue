<script setup>
import { results, spread } from '../recall'
import { number } from '../metrics'
import PositionPlot from './PositionPlot.vue'
defineProps({ step:Number })

const windowTest = [512,640].map(length => ({
  length, rows:['tail','tail_no_window'].map(c => results('SWA',c).find(r=>r.length===length)),
}))
const baseline = layout => number(results('MHA',layout)[0].baseline)
</script>

<template>
  <section class="talk controls">
    <h1>Окно внимания и подсказка в данных</h1>
    <p>Слева меняем маску внимания при тех же весах. Справа проверяем эвристику без обучения.</p>
    <div class="control-grid">
      <div>
        <h2>Окно SWA на MQAR</h2>
        <p>Отключаем окно на обученных весах. Точность в %, среднее ± SD по трём запускам.</p>
        <div v-for="test in windowTest" :key="test.length" class="pair">
          <strong>T = {{ test.length }}</strong>
          <div v-for="(row,i) in test.rows" :key="i" class="bar-row">
            <span>{{ i ? 'Без окна' : 'Окно 512' }}</span><div><div :style="{width:row.mean+'%'}"/></div>{{ spread(row) }}
          </div>
        </div>
        <p class="control-result">При 640 токенах отключение окна поднимает точность с 0,81% до 35,21%.</p>
      </div>
      <div>
        <h2>Позиции в Selective Copying</h2>
        <p>Для каждого ответа берём значимый токен, ближайший к ожидаемой позиции.</p>
        <PositionPlot :key="step"/>
        <p v-if="step" class="control-result appear">Эвристика даёт {{ baseline('mad') }}% на MAD и {{ baseline('uniform') }}% при равномерном выборе позиций. В основной задаче используем второй вариант.</p>
      </div>
    </div>
  </section>
</template>

<style>
.control-grid { display:grid; grid-template-columns:1fr 1fr; gap:80px; margin-top:49px }
.control-grid h2 { margin-bottom:13px }
.control-grid h2 + p { min-height:100px }
.pair { border-top:1px solid var(--line); padding:11px 0 15px }
.bar-row { display:grid; grid-template-columns:130px 1fr 175px; text-align:right; align-items:center; height:43px; gap:14px; font-size:26px }
.bar-row > span { text-align:left }
.bar-row > div { background:#e2e5e4; height:19px }
.bar-row > div > div { background:var(--ink); height:100% }
.bar-row:last-child > div > div { background:var(--accent) }
.control-grid .position-plot { margin:0 0 42px; display:block }
.control-grid p.control-result { color:var(--accent); margin-top:17px; font-size:29px }
</style>
