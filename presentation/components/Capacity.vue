<script setup>
import { results, spread } from '../recall'
const rows = ['MHA', 'Linear', 'GDN', 'KDA', 'GLA + Conv'].map(model => {
  const values = results(model, 'capacity').sort((a,b) => a.pairs - b.pairs)
  const last = values.at(-1)
  return { model, values, exact: {mean:last.exact, sd:last.exactSD} }
})
</script>

<template>
  <section class="talk capacity">
    <h1>Ёмкость памяти на MQAR</h1>
    <p>Длина фиксирована на 64 токенах. Обучение на 4 и 8 парах. Среднее ± SD по трём запускам, %.</p>
    <div class="cap-grid">
      <div class="tech-row"><span></span><strong>Точность по отдельным запросам</strong><strong>Все ответы верны</strong></div>
      <div class="tech-row"><strong>Модель</strong><span>4 пары</span><span>8 пар</span><span>12 пар</span><span>16 пар</span><span>16 пар</span></div>
      <div v-for="r in rows" :key="r.model" class="tech-row">
        <strong>{{ r.model }}</strong>
        <span v-for="v in r.values" :key="v.pairs">{{ spread(v) }}</span>
        <span class="best">{{ spread(r.exact) }}</span>
      </div>
    </div>
    <p class="tech-end">При 16 парах MHA правильно отвечает на 95,35% запросов, но только в 44,69% примеров верны все ответы. У GLA со свёрткой полностью верны 97,86% примеров.</p>
  </section>
</template>

<style>
.cap-grid { margin:51px 0 42px }
.cap-grid .tech-row { grid-template-columns:185px repeat(4,1fr) 265px; font-size:26px }
.cap-grid .tech-row:first-child { border:0 }
.cap-grid .tech-row:first-child > :nth-child(2) { grid-column:2/6; text-align:center }
.cap-grid .tech-row > :last-child { border-left:1px solid var(--line); margin-left:22px }
.cap-grid .tech-row > :nth-last-child(2) { padding-right:11px }
</style>
