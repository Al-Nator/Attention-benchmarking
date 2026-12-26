<script setup>
import { csvParse } from 'd3-dsv'
import { scaleLog, scaleLinear } from 'd3-scale'
import { line, curveStepAfter } from 'd3-shape'
import data from '../../results/metrics/pareto.csv?raw'
import { labels, spread } from '../recall'
defineProps({step:Number})

const source = csvParse(data).filter(r => +r.length === 2048 && r.complete === 'True')
const panels = [['tail','MQAR, 4 запроса в конце'],['uniform','Selective Copying, 16 токенов']].map(([condition,title]) => {
  const rows = source.filter(r => r.condition === condition).map(r => ({
    name:labels[r.architecture], size:r.state_bytes/1024, mean:r.accuracy*100, sd:r.accuracy_sd*100,
    frontier:r.pareto === 'True',
  }))
  const best = rows.filter(r => r.frontier).sort((a,b) => a.size-b.size)
  return {title, rows, best, leader:best.at(-1)}
})
// Magnify the small differences between 512, 516 and 560 KiB.
const scale = scaleLog([1,16384-511],[60,640])
const x = size => scale(size-511)
const y = scaleLinear([0,100],[318,32])
const path = line().curve(curveStepAfter).x(r => x(r.size)).y(r => y(r.mean))
</script>

<template>
  <section class="talk frontier">
    <h1>Точность при ограниченной памяти</h1>
    <p>2 048 токенов · точность в % по трём запускам · граница Парето выделена синим</p>
    <div class="frontier-grid">
      <div v-for="(p,j) in panels" :key="p.title">
        <h2>{{ p.title }}</h2>
        <svg width="696" height="400" fill="currentColor">
          <g v-for="v in [0,25,50,75,100]" :key="v" :transform="'translate(0,'+y(v)+')'">
            <text x="46" y="7" text-anchor="end">{{ v }}</text>
            <line x1="60" x2="640" stroke="#c9ceca"/>
          </g>
          <g v-for="tick in [512,516,560,1024,4096,16384]" :key="tick">
            <text :x="x(tick)" y="352" text-anchor="middle">{{ tick }}</text>
          </g>
          <text x="352" y="389" text-anchor="middle">Состояние двух слоёв, KiB</text>
          <path :d="path(p.best)" :key="j === 1 ? step : 0" fill="none" stroke="#2353ca" stroke-width="3" class="trace"/>
          <circle v-for="r in p.rows" :key="r.name" :cx="x(r.size)" :cy="y(r.mean)"
            :fill="r.frontier ? '#2353ca' : '#687385'" :r="r.frontier ? 8 : 5">
            <title>{{ r.name }} · {{ r.size }} KiB · {{ spread(r) }}%</title>
          </circle>
          <text v-for="(r,i) in p.best" :key="r.name" fill="#2353ca" font-weight="900"
            :x="x(r.size)+(i===1 ? -14 : 14)" :text-anchor="i===1?'end':'start'" :y="y(r.mean)+(i ? 7 : -10)">{{ r.name }}</text>
          <text v-if="!j" :x="x(560)+14" :y="y(25)+6">GLA + Conv</text>
          <text :x="x(16384)" :y="y(p.rows.find(r=>r.name==='MHA').mean)-16" text-anchor="middle">MHA</text>
          <text :x="x(560)+14" :y="y(p.rows.find(r=>r.name===(j ? 'KDA':'GDN')).mean)+12">{{ j ? 'KDA':'GDN' }}</text>
        </svg>
        <div class="winner" :class="{active:step >= j, appear:step===j}">
          <strong>{{ p.leader.name }}</strong>{{ spread(p.leader) }}% при {{ p.leader.size }} KiB
        </div>
      </div>
    </div>
    <p class="tech-end">Каждая ступень показывает лучшую среднюю точность в пределах бюджета. Для сравнения близких значений участок оси памяти от 512 до 560 KiB растянут.</p>
  </section>
</template>

<style>
.frontier-grid { display:grid; grid-template-columns:1fr 1fr; gap:58px; margin:34px 0 25px }
.frontier-grid svg { display:block; font-size:22px; margin:9px 0 }
.frontier-grid .winner { display:flex; align-items:center; gap:25px; font-size:30px }
.frontier-grid .winner strong { font-size:43px }
.frontier-grid .active { color:var(--accent) }
</style>
