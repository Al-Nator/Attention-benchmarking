<script setup>
import { measurements, stableCount } from '../metrics.js'
import grid from '../../configs/layers.json'

defineProps({ step: Number })
const params = [
  ['Длина контекста', '128–65 536 токенов'],
  ['Батч', '1, 4, 16, 32'],
  ['Ширина слоя', '1 024'],
  ['Головы × размер', '8 × 128, 16 × 64, 32 × 32'],
  ['Окно SWA', [...grid.windows.values, 512].sort((a,b) => a-b).join(', ')],
]
</script>

<template>
  <section class="talk protocol">
    <h1>Как измеряли время слоя</h1>
    <p>NVIDIA A100 PCIe 80 GB · BF16 · PyTorch 2.9.1 · FlashAttention-2 · FLA · FlashInfer</p>
    <div class="protocol-layout">
      <div>
        <div class="sample"><strong>{{ measurements.length }}</strong> конфигураций</div>
        <div v-for="[key, value] in params" :key="key" class="param"><span>{{ key }}</span>{{ value }}</div>
      </div>
      <div>
        <h2>Один слой со всеми проекциями</h2>
        <div class="modes">
          <div><b>Forward + backward</b>Прямой проход и градиенты без шага оптимизатора</div>
          <div><b>Prefill</b>Обработка префикса и построение кеша</div>
          <div><b>Decode</b>Один новый токен с обновлением состояния</div>
        </div>
      </div>
    </div>
    <div class="event-flow" :class="{ timed: step }">
      <span>Прогрев</span><span>Старт</span><span>Вызов слоя</span><span>Стоп</span><span>Синхронизация</span>
    </div>
    <p class="protocol-note" :key="step" v-if="!step">Для decode перед каждым вызовом восстанавливаем префикс вне замера.</p>
    <p v-else class="protocol-note appear">CUDA Events · 3 серии · медиана и p10/p90 · {{ stableCount }} стабильных точек. Память измеряем отдельно.</p>
  </section>
</template>

<style>
.protocol-layout { margin: 54px 0 44px; display: grid; grid-template-columns: 620px 1fr; gap: 91px }
.sample { display: flex; align-items: baseline; gap: 22px; font-size: 38px; letter-spacing: -.03em; margin-bottom: 18px }
.sample strong { font-size: 103px; line-height: 1; color: var(--accent) }
.param { border-top: 1px solid var(--line); display:flex; justify-content:space-between; padding: 11px 0; font-size: 26px }
.protocol-layout h2 { margin: 12px 0 23px }
.modes > div { border-top: 1px solid var(--line); padding: 14px 0 21px; font-size: 26px }
.modes b { display: block; font-size: 30px; font-weight: 900; margin-bottom: 4px }
.event-flow { display: flex; align-items: center; justify-content: space-between; font-size: 26px }
.event-flow span { display: flex; align-items: center; transition: color .4s }
.event-flow span + span::before { content: '⟶'; margin-right: 68px; font-size: 38px; color: #78889a }
.event-flow.timed span:nth-child(n+2):nth-child(-n+4),
.event-flow.timed span:nth-child(n+3):nth-child(-n+4)::before { color: var(--accent); font-weight: 900 }
.talk .protocol-note { font-size: 26px; margin-top: 23px }
</style>
