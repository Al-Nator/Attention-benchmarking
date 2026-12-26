<script setup>
import { measurements, number } from '../metrics'
const rows = [128, 512, 1024].map(window => {
  const values = measurements.filter(r => r.architecture === 'swa' && +r.window_size === window
    && +r.B === 4 && +r.length === 16384)
  const time = mode => +values.find(r => r.mode === mode).latency_p50_ms
  return { window, fb: time('forward_backward'), prefill: time('prefill'), decode: time('decode') }
})
</script>

<template>
  <section class="talk window-study">
    <h1>Размер окна SWA и доступный контекст</h1>
    <p>Окно W включает текущую позицию. Каждый слой расширяет доступную историю на W − 1 токен.</p>
    <div class="tech-columns">
      <div>
        <h2>Время одного слоя, мс</h2>
        <p>Батч 4 · 16 384 токена · 4 KV-головы</p>
        <div class="tech-row"><strong>Окно</strong><strong>F+B</strong><strong>Prefill</strong><strong>Decode</strong></div>
        <div v-for="r in rows" :key="r.window" class="tech-row">
          <strong>{{ r.window }}</strong><span>{{ number(r.fb) }}</span>
          <span>{{ number(r.prefill) }}</span><span>{{ number(r.decode, 3) }}</span>
        </div>
        <p>При росте окна в 8 раз prefill замедляется в 1,76 раза. Разница в decode меньше 0,02 мс.</p>
      </div>
      <div>
        <h2>Два слоя с окном 512</h2>
        <p>Для запроса на позиции 1 026 самая ранняя доступная позиция равна 1 026 − 2 × 511 = 4.</p>
        <svg width="625" height="213" fill="currentColor">
          <path d="M66 160 H310 V101 H529 V42" fill="none" stroke="#2353ca" stroke-width="5"/>
          <g v-for="([x,y,label], i) in [[66,160,'4'],[310,101,'515'],[529,42,'1 026']]" :key="x">
            <circle :cx="x" :cy="y" r="9" fill="#2353ca"/>
            <text :x="i ? x+45 : x" :y="y+40" text-anchor="middle">{{ label }}</text>
            <text v-if="i < 2" :x="x+120" :y="y-17" text-anchor="middle">+511</text>
          </g>
          <text x="0" y="200">3</text><path d="M3 153 l14 14 m-14 0 l14 -14" stroke="currentColor" stroke-width="4"/>
        </svg>
        <p>Значение на позиции 3 уже недоступно.</p>
      </div>
    </div>
    <p class="tech-end">В паре Overwrite длины 1 027 меняется только токен на позиции 3. Верные ответы разные. SWA выдаст одинаковый прогноз и угадает максимум один ответ из двух.</p>
  </section>
</template>

<style>
.window-study svg { font-size:26px }
.window-study .tech-columns { margin:41px 0 16px }
.window-study .tech-row { height:58px }
</style>
