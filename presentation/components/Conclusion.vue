<script setup>
defineProps({go:Function})
const insights = [
  ['8K', 'Порог ускорения', 'На A100 при батче 1 GDN обгоняет MHA в прямом и обратном проходах с 8K. В decode устойчивого выигрыша нет.'],
  ['936×', 'Размер состояния', 'На 64K кеш MHA в 936 раз больше состояния KDA. При прямом и обратном проходах пик памяти KDA втрое выше.'],
  ['560 KiB', 'Точность при одном бюджете', 'При 2 048 токенах KDA точнее GDN в поиске по ключу. На копировании у GDN выше среднее, но велик разброс.'],
]
const topics = ['Тайминг','Головы','Окно SWA','Дельта-правило','Ёмкость MQAR','Позиции MAD','Реализации','Параметры и LR','Замеры на 64K','Расчёт памяти']
</script>

<template>
  <section class="talk conclusion">
    <h1>Выводы</h1>
    <a href="https://github.com/Al-Nator/Attention-benchmarking" target="_blank" rel="noopener">Код и результаты на GitHub ↗</a>
    <div class="takeaways">
      <div v-for="([value,label,text],i) in insights" :key="label" class="appear" :style="{animationDelay:i*.13+'s'}">
        <strong>{{ value }}</strong><h2>{{ label }}</h2><p>{{ text }}</p>
      </div>
    </div>
    <p>Замеры скорости и памяти относятся к одному слою на A100 и длинам до 65 536 токенов. Качество проверяли у двухслойных моделей на синтетических задачах до 2 049 токенов.</p>
    <nav aria-label="Дополнительные материалы">
      <button v-for="(topic,i) in topics" :key="topic" @click.stop="go(16+i)">{{ topic }}</button>
    </nav>
  </section>
</template>

<style>
.conclusion a { position:absolute; top:91px; right:74px; color:var(--accent); text-decoration:none; border:none }
.takeaways { display:grid; grid-template-columns:1fr 1fr 1.08fr; gap:55px; margin:72px 0 32px; border-bottom:1px solid var(--line); padding-bottom:40px }
.takeaways strong { font-size:98px; color:var(--accent); line-height:1 }
.takeaways h2 { font-size:33px; margin:23px 0 16px }
.takeaways p { font-size:29px; letter-spacing:-.012em }
.conclusion nav { display:grid; grid-template-columns:repeat(5,1fr); gap:13px 0; margin-top:42px }
.conclusion button { border:none; padding:0; text-align:left; background:none; color:var(--accent); font:inherit; font-size:25px; cursor:pointer }
.conclusion :is(a,button):hover { text-decoration:underline }
</style>
