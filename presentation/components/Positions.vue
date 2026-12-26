<script setup>
import { number } from '../metrics'
import { results } from '../recall'
import katex from 'katex'
const distribution = katex.renderToString('P_j = j-1 + X_j, \\quad X_j \\sim \\mathrm{Binom}(N,j/16)', { displayMode:true })
const layouts = ['mad', 'uniform'].map(c => results('MHA', c))
const rows = layouts[0].map((r, i) => ({
  length:r.length, mad:r.baseline, uniform:layouts[1][i].baseline,
}))
</script>

<template>
  <section class="talk positions">
    <h1>Позиционная подсказка в MAD</h1>
    <p>16 значимых токенов, N = T − 33 пустых позиций до маркера. Нумеруем токены с 1, позиции с 0.</p>
    <div class="tech-columns">
      <div>
        <h2>Позиция j-го токена</h2>
        <p>Для каждого пробела независимо выбираем один из 16 токенов и вставляем пробел перед ним.</p>
        <div v-html="distribution" />
        <p>Среднее расстояние между соседями равно 1 + N/16. Стандартное отклонение позиции восьмого токена равно √N / 2.</p>
        <p>При T = 256 это 14,9 и 7,5 позиции.<br>При T = 2 048 уже 126,9 и 22,5 позиции.</p>
      </div>
      <div>
        <h2>Точность эвристики, %</h2>
        <p>Для каждого ответа берём ближайший к ожидаемой позиции непустой токен.</p>
        <div class="tech-row"><strong>Длина</strong><strong>MAD</strong><strong>Uniform</strong></div>
        <div v-for="r in rows" :key="r.length" class="tech-row">
          <span>{{ r.length }}</span><span class="best">{{ number(r.mad) }}</span><span>{{ number(r.uniform) }}</span>
        </div>
      </div>
    </div>
    <p class="tech-end">В MAD расстояния растут быстрее разброса. На длинных входах позиция почти выдаёт ответ. Этот опыт не показывает, пользуются ли подсказкой сами модели.</p>
  </section>
</template>

<style>
.positions .katex-display { color:var(--accent); margin:28px 0; font-size:26px }
.positions .tech-columns { margin:44px 0 19px }
</style>
