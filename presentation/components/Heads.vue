<script setup>
import { scaleLinear } from 'd3-scale'
import katex from 'katex'
import { measurements, names, number } from '../metrics'

const heads = [8,16,32]
const colors = ['#161d2a','#2353ca','#933e70']
const rows = ['full_mha','full_gqa','linear','gla','gdn','kda'].map(arch => {
  const times = heads.map(h => +measurements.find(r => r.architecture === arch && +r.H_q === h
    && +r.B === 4 && +r.length === 16384 && r.mode === 'forward_backward').latency_p50_ms)
  return {model:names[arch], times}
})
const x = scaleLinear([10,75],[127,772])
const formula = katex.renderToString('HD^2 = d_{\\rm model} D = 1\\,024 D')
</script>

<template>
  <section class="talk heads">
    <h1>Разбиение слоя на головы</h1>
    <p>Ширина 1 024 · батч 4 · 16 384 токена · медиана времени прямого и обратного проходов, мс</p>
    <div class="tech-columns">
      <div>
        <div class="head-key">
          <strong v-for="(h,i) in heads" :key="h" :style="{color:colors[i]}">● {{ h }} × {{ 1024/h }}</strong>
        </div>
        <svg width="803" height="426" fill="currentColor">
          <g v-for="tick in [10,20,30,40,50,60,70]" :key="tick">
            <line :x1="x(tick)" :x2="x(tick)" y1="15" y2="385" stroke="#c9ceca"/>
            <text :x="x(tick)" y="415" text-anchor="middle">{{ tick }}</text>
          </g>
          <g v-for="(r,j) in rows" :key="r.model" :transform="'translate(0,'+(44+j*62)+')'">
            <text font-weight="900" y="8">{{ r.model }}</text>
            <line x1="127" x2="772" stroke="#d4d7d4"/>
            <circle v-for="(t,i) in r.times" :key="i" :cx="x(t)" :cy="(i-1)*15" r="7" :fill="colors[i]">
              <title>{{ number(t) }} мс</title>
            </circle>
          </g>
        </svg>
      </div>
      <div>
        <h2>Размер состояния GDN</h2>
        <div v-html="formula" />
        <p>H матриц размера D × D в FP32. При фиксированной ширине объём матриц пропорционален размеру головы D.</p>
        <div class="head-bars" v-for="(h,i) in heads" :key="h">
          <span>{{ h }} × {{ 1024/h }}</span><div :style="{width:8/h*100+'%',background:colors[i]}"/>{{ 4096/h }} KiB
        </div>
        <p>Ещё 24 KiB занимают буферы свёрток.</p>
      </div>
    </div>
    <p class="tech-end">При переходе с 8 на 32 головы матрицы GDN уменьшаются вчетверо, а время растёт с 26,88 до 29,28 мс. В этой серии одновременно меняются число голов и размер каждой головы.</p>
  </section>
</template>

<style>
.heads .tech-columns { grid-template-columns:803px 1fr; margin:50px 0 21px }
.heads svg { font-size:24px }
.head-key { display:flex; justify-content:space-evenly; padding-left:73px }
.head-bars { display:grid; align-items:center; grid-template-columns:125px 1fr 110px; gap:14px; height:51px }
.head-bars > div { height:21px }
</style>
