import { csvParse } from 'd3-dsv'
import quality from '../results/metrics/quality.csv?raw'
import transfer from '../results/metrics/transfer.csv?raw'
import { names, number } from './metrics'

export const labels = { ...names, gla_conv: 'GLA + Conv' }
const parse = csv => csvParse(csv, row => ({
  model: labels[row.architecture], task: row.task, condition: row.condition,
  length: +row.length, mean: 100 * row.accuracy, sd: 100 * row.accuracy_sd,
  baseline: 100 * row.baseline_accuracy, pairs: +row.num_kv_pairs,
  lr: +row.lr, parameters: +row.parameters,
  exact: 100 * row.exact_match, exactSD: 100 * row.exact_match_sd,
}))

export const scores = parse(quality)
const checks = parse(transfer)
export const results = (model, condition) => checks
  .filter(row => row.model === model && row.condition === condition)
  .sort((a, b) => a.length - b.length)
export const spread = row => number(row.mean) + ' ± ' + number(row.sd)
