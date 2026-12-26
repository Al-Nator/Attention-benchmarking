<script setup>
import { ref, watch } from 'vue'
import { gsap } from 'gsap'
import katex from 'katex'
import { series } from '../metrics'

const props = defineProps({ step: Number })
const diagrams = ref()
const configs = [
  ['MHA', 16, '1706.03762'], ['GQA', 4, '2305.13245'], ['MQA', 1, '1911.02150'],
].map(([model, heads, paper]) => ({ model, heads, paper, mib: series(model, 'prefill').at(-1).state / 1024 }))
const variants = [
  ['SWA', '2310.06825', 'Хранит последние 512 токенов.'],
  ['NSA', '2502.11089', 'Сочетает окно, сжатие и выбор блоков.'],
  ['MLA', '2405.04434', 'Хранит сжатую запись каждого токена.'],
]
const softmax = katex.renderToString(String.raw`y_t=\dfrac{\sum_{i\le t}\exp(q_t^\top k_i/\sqrt d)\,v_i}{\sum_{i\le t}\exp(q_t^\top k_i/\sqrt d)}`)
const x = i => 17 + 27 * i
const group = (i, heads) => x((Math.floor(i * heads / 16) + .5) * 16 / heads - .5)

// Move the sixteen KV endpoints into their shared groups.
watch(() => props.step, (step, prev) => {
  if (step <= prev || matchMedia('(prefers-reduced-motion: reduce)').matches) return
  const chart = diagrams.value.children[step]
  gsap.fromTo(chart.querySelectorAll('line'), {attr:{x2:i => group(i, configs[prev].heads)}},
    {attr:{x2:i => group(i, configs[step].heads)}, duration:.55, ease:'power2.inOut', overwrite:true})
  gsap.fromTo(chart.querySelectorAll('.kv-node'), {opacity:0}, {opacity:1, delay:.32, duration:.28, overwrite:true})
}, {flush:'post'})
</script>

<template>
  <section class="talk sharing">
    <h1>Как головы делят ключи и значения</h1>
    <p>16 голов запросов · один слой · кеш в BF16 для одной последовательности длиной 64K</p>
    <div ref="diagrams" class="sharing-diagrams">
      <div v-for="({model, heads, paper, mib}, j) in configs" :key="model" :class="{revealed:j <= step}">
        <h2><a :href="'https://arxiv.org/abs/'+paper" target="_blank" rel="noopener">{{ model }}</a></h2>
        <svg width="439" height="180" aria-hidden="true">
          <line v-for="i in 16" :key="i" :x1="x(i-1)" y1="27" :x2="group(i-1,heads)" y2="145" stroke="#7186af" stroke-width="2"/>
          <circle v-for="i in 16" :key="'q'+i" :cx="x(i-1)" cy="27" r="9" fill="#161d2a"/>
          <g v-for="h in heads" :key="'k'+h" class="kv-node" :transform="'translate('+group((h-1)*16/heads,heads)+',145)'">
            <rect x="-11" y="-13" width="22" height="12" fill="#2353ca"/>
            <rect x="-11" y="1" width="22" height="12" fill="#89a7eb"/>
          </g>
        </svg>
        <span>{{ heads }} {{ ['KV-голов','KV-головы','KV-голова'][j] }}</span>
        <strong>{{ mib }} MiB</strong>
      </div>
    </div>
    <div class="other-kv">
      <div><h2>Полное внимание</h2><div v-html="softmax" /></div>
      <div>
        <p v-for="[name, paper, idea] in variants" :key="name">
          <a :href="'https://arxiv.org/abs/'+paper" target="_blank" rel="noopener">{{ name }}</a>{{ idea }}
        </p>
      </div>
    </div>
  </section>
</template>

<style>
.sharing a, .rules a { color:inherit; border:0; font-weight:900; text-decoration:none }
.sharing a:hover, .rules a:hover { text-decoration:underline }
.sharing-diagrams { display:flex; justify-content:space-between; margin:48px 0 42px; text-align:center }
.sharing-diagrams > div { opacity:.22; transition:opacity .4s }
.sharing-diagrams .revealed { opacity:1 }
.sharing-diagrams svg { display:block; margin:8px 0 }
.sharing-diagrams strong { display:block; font-size:62px; color:var(--accent) }
.other-kv { border-top:1px solid var(--line); display:grid; grid-template-columns:1fr 1.22fr; padding-top:32px }
.other-kv h2 { margin-bottom:17px }
.other-kv .katex { font-size:32px }
.other-kv p { display:flex; align-items:center; height:56px }
.other-kv a { width:102px; color:var(--accent) }
</style>
