<script setup>
import { computed } from 'vue'
import katex from 'katex'
import { number, series, tokens } from '../metrics'
import ScalingPlot from './ScalingPlot.vue'

const props = defineProps({ step: Number })
const length = computed(() => [512,8192,65536][props.step])
const states = [
  ['MHA', '#161d2a'], ['GQA', '#45697d', '12 5'], ['MQA', '#656c82', '4 6'],
  ['SWA', '#007263', '14 6'], ['KDA', '#2353ca'],
].map(([model, color, dash]) => ({
  name:model === 'KDA' ? 'GDN, KDA' : model, color, dash, data:series(model, 'prefill'),
}))
const curves = computed(() => states.map(c => ({...c, data:c.data.filter(p => p.length <= length.value)})))
const formulas = [
  ['KV-кеш MHA', 'M_{\\rm KV}=2BLH_{kv}d\\,s'],
  ['Матрицы GDN и KDA', 'M_{S}=BHd_kd_v\\,s_S'],
].map(([title, eq]) => ({title, html:katex.renderToString(eq)}))
const peak = model => number(series(model, 'forward_backward').at(-1).peak)
</script>

<template>
  <section class="talk memory">
    <h1>Кеш при генерации и пик при обучении</h1>
    <p>Один слой · батч 1 · 16 голов по 64 · KV-кеш в BF16 (2 байта) · матрицы в FP32 (4 байта)</p>
    <div class="memory-layout">
      <div>
        <h2>Состояние после prefill</h2>
        <ScalingPlot :curves="curves" :ticks="[32,128,512,2048,8192,32768,131072,262144]"
          :key="length" :width="756" :height="463" state labels />
      </div>
      <div>
        <h2>На длине {{ tokens(length) }}</h2>
        <div v-for="({title,html},i) in formulas" :key="title" class="memory-equation">
          <span>{{ title }}</span><div v-html="html"/>
          <strong :key="length" class="appear">{{ i ? '256 KiB' : curves[0].data.at(-1).state / 1024 + ' MiB' }}</strong>
        </div>
        <p>В GDN и KDA буферы свёрток добавляют 24 KiB. Всего на слой приходится 280 KiB.</p>
      </div>
    </div>
    <p class="finding appear" :key="step">{{ [
      'При 512 токенах кеши GQA и SWA совпадают по размеру. Дальше кеш SWA остаётся постоянным.',
      'При 8K кеш MHA вырос до 32 MiB. Состояние GDN и KDA по-прежнему занимает 280 KiB.',
      'На 64K состояние KDA в 936 раз меньше кеша MHA. Пик памяти KDA при обучении втрое выше.',
    ][step] }}</p>
    <p class="criterion">Пик выделенной памяти PyTorch за прямой и обратный проходы на 64K у MHA {{ peak('MHA') }} GiB, у KDA {{ peak('KDA') }} GiB.</p>
  </section>
</template>

<style>
.memory-layout { display:grid; grid-template-columns:756px 1fr; gap:64px; margin:42px 0 25px }
.memory-layout h2 { font-size:33px; margin-bottom:18px }
.memory-equation { display:grid; grid-template-columns:1fr auto; align-items:center; border-top:1px solid var(--line); padding:22px 0 32px }
.memory-equation span:first-child { grid-column:1/-1 }
.memory-equation strong { font-size:45px; color:var(--accent) }
.memory-equation div { font-size:29px }
.memory-layout p { margin-top:10px }
</style>
