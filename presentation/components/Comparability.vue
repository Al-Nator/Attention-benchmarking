<script setup>
import { models, number } from '../metrics'
import { scores } from '../recall'
const rows = [...models,'GLA + Conv'].map(model => ({
  model, runs:['mqar','overwrite','selective_copying'].map(task => scores.find(r => r.model === model && r.task === task)),
}))
</script>

<template>
  <section class="talk compare-runs">
    <h1>Размер моделей и выбранный LR</h1>
    <p>Число параметров в миллионах и выбранный начальный LR (синим) для каждой задачи.</p>
    <div class="compare-grid">
      <div>
        <div class="compare-line"><strong>Модель</strong><strong>MQAR</strong><strong>Overwrite</strong><strong>Selective Copying</strong></div>
        <div v-for="r in rows" :key="r.model" class="compare-line">
          <strong>{{ r.model }}</strong>
          <div v-for="(run,i) in r.runs" :key="i">
            <template v-if="run">{{ number(run.parameters/1e6) }}<span>{{ number(run.lr,4) }}</span></template>
            <template v-else>нет запуска</template>
          </div>
        </div>
      </div>
      <div>
        <h2>Одинаковые условия</h2>
        <p>Два блока ширины 1 024, 16 голов, одни и те же данные на задачу. Батч 64, 4 000 шагов AdamW.</p>
        <h2>Что различается</h2>
        <p>Проекции и свёртки меняют размер моделей и число FLOPs. Размер словаря влияет на эмбеддинги и классификатор.</p>
        <h2>Выбор LR</h2>
        <p>Сравниваем среднюю потерю на валидации по трём запускам.</p>
      </div>
    </div>
  </section>
</template>

<style>
.compare-grid { display:grid; grid-template-columns:912px 1fr; gap:67px; margin-top:39px }
.compare-line { display:grid; grid-template-columns:153px repeat(3,1fr); align-items:center; font-size:26px; height:49px; text-align:right; border-bottom:1px solid var(--line) }
.compare-line strong:first-child { text-align:left }
.compare-line span { display:inline-block; width:123px; color:var(--accent); font-weight:900 }
.compare-grid h2 { margin:7px 0 11px }
.compare-grid p { margin-bottom:21px }
</style>
