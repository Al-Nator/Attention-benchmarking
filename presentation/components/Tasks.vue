<script setup>
defineProps({step:Number})
const papers = ['https://arxiv.org/abs/2312.04927', 'https://proceedings.mlr.press/v139/schlag21a.html', 'https://arxiv.org/abs/2403.17844']
const examples = [
  ['MQAR', '4 или 8 пар на 64 токенах', 'A 7 B 3 x x B x A x', {6: '3', 8: '7'}],
  ['Overwrite', '32 записи, один запрос', 'A 7 B 3 A 9 C 5 A', {8: '9'}],
  ['Selective Copying', '16 токенов из 256', '_ A _ B C _ | _ _ _', {7: 'A', 8: 'B', 9: 'C'}],
]
</script>

<template>
  <section class="talk tasks">
    <h1>Три задачи на память</h1>
    <p>В примерах x обозначает шум, _ пустой токен, | начало копирования. На месте точек ошибку не считаем.</p>
    <div v-for="([task, size, input, labels], j) in examples" :key="task" class="aligned" :class="{solved:step >= j}">
      <div><h2><a :href="papers[j]" target="_blank">{{ task }}</a></h2>{{ size }}</div>
      <div>
        <div v-for="line in ['Input','Labels']" :key="line">
          {{ line }}
          <span v-for="(token,i) in input.split(' ')" :key="i" :class="{target:labels[i], updated:j === 1 && i === 5 && step >= j, erased:j === 1 && i === 1 && step >= j}"
            :style="{animationDelay: j === 2 ? Math.max(0,i-7)*.14+'s' : '.25s'}">
            <b v-if="line==='Labels' && labels[i] && step >= j" class="appear" :style="{animationDelay: j === 2 ? (i-7)*.16+'s' : '.3s'}">{{ labels[i] }}</b>
            <template v-else>{{ line === 'Input' ? token : '·' }}</template>
          </span>
        </div>
      </div>
    </div>
    <p class="tech-end">Предсказываем один токен на каждой выделенной позиции за один проход. Метки не сдвигаем. При копировании предыдущие ответы на вход не подаём.</p>
  </section>
</template>

<style>
.tasks a { color:inherit; border:0; text-decoration:none }
.tasks a:hover { color:var(--accent) }
.aligned b { display:block }
.aligned > div > div:first-child .updated { background:#2353ca; color:white; animation:rise .35s ease-out }
.aligned > div > div:first-child .erased { text-decoration:line-through; color:#828792 }
.tasks p + .aligned { margin-top:42px }
.aligned { display:grid; grid-template-columns:475px 1fr; height:165px; border-top:1px solid var(--line); align-items:center }
.aligned h2 { margin-bottom:9px }
.aligned > div > div { display:grid; grid-template-columns:118px repeat(10,1fr); align-items:center; gap:6px; height:57px }
.aligned span { text-align:center; background:#eceeea; line-height:51px; font-size:30px }
.aligned.solved .target { background:#dbe5fd; color:var(--accent); font-weight:900 }
.aligned.solved > div > div + div .target { background:var(--accent); color:white }
</style>
