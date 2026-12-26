import { csvParse } from 'd3-dsv'
import layers from '../results/metrics/layers.csv?raw'
import wins from '../results/metrics/crossovers.csv?raw'

export const names = {
  full_mha: 'MHA', full_gqa: 'GQA', full_mqa: 'MQA', swa: 'SWA', mla: 'MLA', nsa: 'NSA',
  linear: 'Linear', gla: 'GLA', gdn: 'GDN', kda: 'KDA',
}

export const models = Object.values(names)
export const measurements = csvParse(layers)
export const stableCount = measurements.filter(row => row.stable === 'True').length
export const number = (value, digits = 2) => value.toFixed(digits).replace('.', ',')
export const tokens = value => value >= 1024 ? value / 1024 + 'K' : String(value)

// E and W vary heads and window size. Mixing them in would duplicate lengths.
const main = measurements.filter(row => row.series === 'A' || row.series === 'F')
const thresholds = csvParse(wins).filter(row => row.reference === 'full_mha')

export function crossover(model, mode, batch) {
  const match = thresholds.find(row =>
    names[row.architecture] === model && row.mode === mode && +row.B === batch)
  return match ? tokens(+match.first_win) : 'нет'
}

export function series(model, mode, batch = 1) {
  return main.filter(row => names[row.architecture] === model && row.mode === mode && +row.B === batch)
    .map(row => ({
      length: +row.length, ms: +row.latency_p50_ms, stable: row.stable === 'True',
      speed: +row.speedup_full_mha, peak: +row.peak_allocated_bytes / 2 ** 30,
      state: +row.state_logical_bytes / 1024,
    }))
    .sort((a, b) => a.length - b.length)
}
