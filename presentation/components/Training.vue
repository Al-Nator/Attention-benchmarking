<script setup>
import katex from 'katex'
defineProps({step:Number})
const formula = katex.renderToString('x + \\mathrm{Attention}(\\mathrm{LayerNorm}(x))')
const stages = [['288', 'запусков обучения'], ['96', 'моделей на тесте'], ['891', 'проверка переноса']]
</script>

<template>
  <section class="talk training">
    <h1>Один протокол для всех архитектур</h1>
    <p>Ширина 1 024 · 16 голов · два блока без MLP · меняем только механизм внимания</p>
    <div class="model-path">
      <span>Эмбеддинги</span>
      <div><strong>Два блока подряд</strong><div v-html="formula" /></div>
      <span>LayerNorm</span><span>Проекция<br>на словарь</span>
    </div>
    <div class="recipe">
      <p><strong>Данные</strong>12 800 примеров для обучения,<br>по 1 280 для валидации и теста.</p>
      <p><strong>4 000 шагов AdamW</strong>20 эпох, батч 64.<br>Косинусное снижение LR.</p>
      <p><strong>Три начальных LR</strong>0,0001 · 0,0005 · 0,001<br>По три инициализации на LR.</p>
    </div>
    <div class="stages">
      <div v-for="([n, label], i) in stages" :key="n" :class="{reached: !i || step}">
        <strong>{{ n }}</strong>{{ label }}
      </div>
    </div>
    <p v-if="!step" class="appear">10 архитектур на трёх задачах и GLA со свёрткой на двух задачах. По 9 запусков на комбинацию.</p>
    <p v-else class="appear">Выбираем LR по средней потере на валидации для каждой пары модели и задачи. На тех же весах проверяем перенос. Количество параметров и FLOPs у моделей различается.</p>
  </section>
</template>

<style>
.model-path { display:flex; align-items:center; justify-content:space-between; margin:61px 0 51px; font-size:31px }
.model-path > * { display:flex; position:relative; align-items:center }
.model-path > div { flex-direction:column; color:var(--accent); gap:13px }
.model-path .katex { font-size:34px }
.model-path > * + *::before { content:'→'; font-size:45px; color:var(--ink); position:absolute; left:-100px; top:50%; transform:translateY(-50%) }
.recipe { display:grid; grid-template-columns:1.04fr .9fr 1fr; gap:60px; padding:33px 0 43px; border-block:1px solid var(--line) }
.recipe strong { display:block; font-size:34px; margin-bottom:13px }
.stages { display:flex; justify-content:space-between; margin:30px 0 24px }
.stages > div { display:flex; align-items:center; gap:18px }
.stages > div + div::before { content:'→'; margin-right:23px; font-size:46px }
.stages strong { font-size:78px; transition:color .45s }
.stages .reached strong { color:var(--accent) }
.stages > div:last-child strong { transition-delay:.25s }
</style>
