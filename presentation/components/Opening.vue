<script setup>
import AttentionGrid from './AttentionGrid.vue'
</script>

<template>
  <section class="talk opening">
    <div>
      <h1>Attention<br><span>Benchmarking</span></h1>
      <p>Скорость, память и качество<br>десяти механизмов внимания</p>
    </div>
    <AttentionGrid kind="cover" :size="24" />
    <div class="credits">Даниил Аль-Натор, Артём Таратин, Вадим Палысаев<br>ИТМО, 2026</div>
  </section>
</template>
