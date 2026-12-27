/** Everything the training page says, worked out from the metrics. Nothing here is estimated unless it says so. */
import type { Metric, RunConfig } from '../../shared/types'

/** A validation that beat every one before it. `from`: the best until then. */
export interface Improvement {
  step: number
  loss: number
  ppl: number
  from: number | null
}

/** Time in which the trainer was not running. */
export interface Pause {
  step: number
  seconds: number
}

export interface Stats {
  step: number
  maxSteps: number | null
  /** 0..1, or null when the config does not say how long it is. */
  progress: number | null
  /** Unix seconds of the last line. */
  lastT: number | null
  /** Mean training loss of the last steps: one step alone is mostly noise. */
  trainLoss: number | null
  val: Metric | null
  best: Improvement | null
  validations: number
  improvements: Improvement[]
  tokens: number | null
  tokensPerSecond: number | null
  lr: number | null
  vramGb: number | null
  /** Seconds the trainer was running, without the pauses. */
  activeSeconds: number
  pauses: Pause[]
  /** Estimated at the pace of the last steps. */
  secondsLeft: number | null
  /** 0 at the loss of a model that knows nothing, 1 at a loss of 1. It only moves the orb. */
  learned: number
}

/** A gap this much longer (s) than the steps in it need was a stop. A validation and a checkpoint take about ten. */
const STOP = 60
/** Steps that the training loss is averaged over, and steps that the pace is taken from. */
const SMOOTH = 200
const RECENT = 500

const setting = (config: RunConfig | null, group: string, key: string) => {
  const section = config?.[group]
  const inside =
    typeof section === 'object' && section !== null
      ? (section as Record<string, unknown>)[key]
      : undefined
  const value = inside ?? config?.[key]
  return typeof value === 'number' && value > 0 ? value : null
}

interface Interval {
  /** The step it ends at. */
  step: number
  steps: number
  seconds: number
}

function median(values: number[]): number {
  const sorted = values.sort((a, b) => a - b)
  return sorted[Math.floor(sorted.length / 2)] ?? 0
}

/** The time between lines, split into work and stops. */
function timing(metrics: readonly Metric[]) {
  const intervals: Interval[] = []
  let last: Metric | undefined
  for (const metric of metrics) {
    if (last)
      intervals.push({
        step: last.step,
        steps: metric.step - last.step,
        seconds: Math.max(0, metric.t - last.t),
      })
    last = metric
  }
  const pace = median(
    intervals
      .filter(({ steps }) => steps > 0)
      .map(({ steps, seconds }) => seconds / steps),
  )
  const stopped = ({ steps, seconds }: Interval) =>
    Math.max(0, seconds - steps * pace)
  const pauses = intervals
    .map((interval) => ({ step: interval.step, seconds: stopped(interval) }))
    .filter(({ seconds }) => seconds > STOP)
  const work = intervals.filter((interval) => stopped(interval) <= STOP)
  const total = (list: readonly Interval[], field: 'steps' | 'seconds') =>
    list.reduce((sum, interval) => sum + interval[field], 0)
  const end = last?.step ?? 0
  const recent = work.filter(({ step }) => step >= end - RECENT)
  const steps = total(recent, 'steps')
  return {
    pauses,
    activeSeconds: total(work, 'seconds'),
    secondsPerStep: steps > 0 ? total(recent, 'seconds') / steps : null,
  }
}

export function improvementsOf(metrics: readonly Metric[]): Improvement[] {
  const found: Improvement[] = []
  for (const { split, step, loss, ppl } of metrics) {
    if (split !== 'val') continue
    const from = found.at(-1)?.loss ?? null
    if (from === null || loss < from) found.push({ step, loss, ppl, from })
  }
  return found
}

/** Mean of a training field over the last `steps` steps, each line for as many steps as it stands for. */
function recentLoss(train: readonly Metric[], steps: number): number | null {
  const end = train.at(-1)
  if (!end) return null
  let sum = 0
  let weight = 0
  train.forEach(({ step, loss }, i) => {
    if (step <= end.step - steps) return
    const covers = step - (train[i - 1]?.step ?? step - 1)
    sum += loss * covers
    weight += covers
  })
  return weight > 0 ? sum / weight : end.loss
}

/** 0 at the loss of guessing among all the words (`start`), 1 at a loss of 1. */
export const learnedAt = (loss: number, start: number) =>
  Math.min(1, Math.max(0, 1 - Math.log(loss) / Math.log(start)))

function learnedOf(
  loss: number | null,
  train: readonly Metric[],
  config: RunConfig | null,
): number {
  const vocabulary = setting(config, 'model', 'vocab_size')
  const start = vocabulary ? Math.log(vocabulary) : (train[0]?.loss ?? 0)
  return loss === null || start <= 1 ? 0 : learnedAt(loss, start)
}

/** Of the last line, whatever it measured. */
const latestOf = (last: Metric | undefined) => ({
  step: last?.step ?? 0,
  lastT: last?.t ?? null,
  tokensPerSecond: last?.tokens_per_s ?? null,
  lr: last?.lr ?? null,
  vramGb: last?.vram_gb ?? null,
})

/** The metrics as they stood at a step. */
export const until = (metrics: Metric[], step: number | null): Metric[] =>
  step === null ? metrics : metrics.filter((metric) => metric.step <= step)

export function statsOf(metrics: Metric[], config: RunConfig | null): Stats {
  const train = metrics.filter(({ split }) => split === 'train')
  const val = metrics.filter(({ split }) => split === 'val')
  const last = metrics.at(-1)
  const latest = latestOf(last)
  const { step } = latest
  const maxSteps = setting(config, 'train', 'max_steps')
  const tokensPerStep = setting(config, 'train', 'tokens_per_step')
  const improvements = improvementsOf(metrics)
  const best = improvements.at(-1) ?? null
  const { pauses, activeSeconds, secondsPerStep } = timing(metrics)
  const left = maxSteps === null ? null : Math.max(0, maxSteps - step)
  return {
    ...latest,
    maxSteps,
    progress: maxSteps === null ? null : Math.min(1, step / maxSteps),
    trainLoss: recentLoss(train, SMOOTH),
    val: val.at(-1) ?? null,
    best,
    validations: val.length,
    improvements,
    tokens: tokensPerStep === null || !last ? null : step * tokensPerStep,
    activeSeconds,
    pauses,
    secondsLeft:
      left === null || secondsPerStep === null ? null : left * secondsPerStep,
    learned: learnedOf(best?.loss ?? recentLoss(train, SMOOTH), train, config),
  }
}

/** How much the best loss went down over the last `steps` steps. Null when there is nothing before them. */
export function lately(stats: Stats, steps: number): number | null {
  const before = stats.improvements.findLast(
    ({ step }) => step <= stats.step - steps,
  )
  return before && stats.best ? before.loss - stats.best.loss : null
}
