<script setup>
import katex from 'katex'
const eq = tex => katex.renderToString(tex, {displayMode:true})
const steps = [
  ['Забывание', eq('\\widetilde S_t = D_t S_{t-1}')],
  ['Ошибка чтения', eq('e_t = v_t - \\widetilde S_t^{\\top} k_t')],
  ['Запись', eq('S_t = \\widetilde S_t + \\beta_t k_t e_t^{\\top}')],
]
</script>

<template>
  <section class="talk delta">
    <h1>Перезапись по дельта-правилу</h1>
    <p>Одна голова. Строки матрицы S соответствуют компонентам ключа, столбцы компонентам значения.</p>
    <div class="tech-columns">
      <div>
        <div v-for="[label, formula] in steps" :key="label"><strong>{{ label }}</strong><div v-html="formula" /></div>
        <p>В GDN множитель забывания общий для головы. В KDA диагональ D задаёт свой множитель для каждой компоненты ключа.</p>
      </div>
      <div>
        <h2>Чтение по тому же ключу</h2>
        <p>Пусть ключ единичной длины. Для простоты возьмём скалярное значение и отключим забывание.</p>
        <p>В памяти 7, записываем 9. Ошибка равна 2.</p>
        <div class="tech-row"><strong>β</strong><strong>Обновление</strong><strong>Результат</strong></div>
        <div v-for="b in [0, 0.5, 1]" :key="b" class="tech-row">
          <span>{{ String(b).replace('.', ',') }}</span><span>7 + {{ b*2 }}</span><strong class="best">{{ 7 + b*2 }}</strong>
        </div>
      </div>
    </div>
    <p class="tech-end">При β = 1 значение по этому ключу полностью заменяется. Для другого ключа q поправка пропорциональна скалярному произведению qᵀk. Для ортогональных ключей она равна нулю.</p>
  </section>
</template>

<style>
.delta .tech-columns { margin:42px 0 21px }
.delta .tech-columns > div:first-child > div { display:grid; grid-template-columns:238px 1fr; height:103px; align-items:center; border-top:1px solid var(--line) }
.delta .katex-display { margin:0; color:var(--accent) }
</style>
