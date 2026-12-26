<script setup>
import katex from 'katex'
defineProps({step:Number})
const formula = tex => katex.renderToString(tex)
const linear = [
  'S_t=S_{t-1}+\\phi(k_t)v_t^\\top',
  'z_t=z_{t-1}+\\phi(k_t)',
  'y_t=\\dfrac{S_t^\\top\\phi(q_t)}{z_t^\\top\\phi(q_t)}',
].map(formula)
const gated = formula('S_t=D_t S_{t-1}+k_t v_t^\\top')
const delta = [
  '\\widetilde S_t = D_t S_{t-1}',
  'S_t=\\widetilde S_t+\\beta_t k_t\\underbrace{(v_t-\\widetilde S_t^\\top k_t)^\\top}_{\\text{ошибка чтения}}',
].map(formula)
</script>

<template>
  <section class="talk rules">
    <h1>Запись и чтение в линейном внимании</h1>
    <p>Одна голова без выходных проекций. S хранит ассоциации, z задаёт нормировку для Linear.</p>
    <div class="rule-pair">
      <div>
        <h2><a href="https://arxiv.org/abs/2006.16236" target="_blank">Linear</a></h2>
        <p>Добавляем пару ключа и значения.</p>
        <div v-html="linear[0]" /><div v-html="linear[1]" />
        <p>Читаем по запросу и нормируем.</p>
        <div v-html="linear[2]" />
      </div>
      <div v-if="!step" class="outer-product">
        <h2>Одна запись в матрицу</h2>
        <p>Пример для головы размерности 4</p>
        <div class="rank-one">
          <span>φ(k) ↓</span><strong>vᵀ →</strong>
          <b v-for="(k,i) in [1,2,1,3]" :key="'v'+i" class="value">{{ k }}</b>
          <template v-for="(k,i) in [2,1,3,1]" :key="i">
            <b class="key">{{ k }}</b>
            <span v-for="(v,j) in [1,2,1,3]" :key="j" class="product-cell appear"
              :style="{background:'rgba(35,83,202,'+(.07+k*v*.055)+')', animationDelay:((i+j)*0.1+.2)+'s'}">
              {{ k*v }}
            </span>
          </template>
        </div>
      </div>
      <div v-else>
        <div :class="{lit:step === 1}">
          <h2><a href="https://arxiv.org/abs/2312.06635" target="_blank">GLA</a></h2>
          <p>Перед записью ослабляем старые ассоциации.</p>
          <div v-html="gated" />
        </div>
        <div :class="{lit:step === 2, dim:step === 1}" class="correction">
          <h2><a href="https://arxiv.org/abs/2412.06464" target="_blank">Gated DeltaNet (GDN)</a> и <a href="https://arxiv.org/abs/2510.26692" target="_blank">KDA</a></h2>
          <div v-for="eq in delta" :key="eq" v-html="eq" />
        </div>
      </div>
    </div>
    <p :key="step" class="tech-end appear">{{ [
      'Матрица S сохраняет размер d × d при любой длине входа. Для чтения достаточно S и вектора z.',
      'В GLA диагональная матрица D управляет забыванием по компонентам ключа.',
      'Поправка пропорциональна ошибке чтения. В GDN множитель забывания общий для головы. В KDA у каждой компоненты ключа свой множитель.',
    ][step] }}</p>
  </section>
</template>

<style>
.rule-pair { display:grid; grid-template-columns:1fr 1.15fr; gap:76px; margin:41px 0 23px; min-height:480px }
.rule-pair > div { border-top:1px solid var(--line); padding-top:21px }
.rule-pair p { margin:12px 0 }
.rule-pair .katex { font-size:38px; display:block; margin:24px 0 }
.rule-pair > div:first-child p:nth-of-type(2) { margin-top:48px }
.rule-pair .correction { border-top:1px solid var(--line); padding-top:23px; margin-top:32px }
.rule-pair h2, .rule-pair .lit .katex { color:var(--accent) }
.rule-pair .lit .katex { animation:rise .38s ease-out }
.correction.dim { opacity:.24 }
.rank-one { display:grid; grid-template-columns:115px repeat(4,67px); grid-template-rows:33px repeat(5,59px); gap:5px; place-content:center; text-align:center; align-items:center; margin-top:20px }
.rank-one strong { grid-column:2/6; text-align:left }
.rank-one > span:first-child { grid-row:1/3; align-self:end; margin-bottom:13px }
.rank-one .key,.rank-one .value { color:var(--accent) }
.product-cell { line-height:59px }
</style>
