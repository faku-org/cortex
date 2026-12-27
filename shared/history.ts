import type { Metric } from './types'

/**
 * Appends one metric. After a crash the trainer resumes from its last checkpoint and writes some steps again:
 * the lines it is about to repeat go away, so every step is there once.
 */
export function append(list: Metric[], metric: Metric): void {
  const repeats = ({ step, split }: Metric) =>
    metric.split === 'train'
      ? step >= metric.step
      : step > metric.step || (step === metric.step && split === 'val')
  while (list.length > 0 && repeats(list.at(-1)!)) list.pop()
  list.push(metric)
}

/** The mean of some training steps in a row, standing at the last one. */
function mean(steps: readonly Metric[]): Metric {
  const last = steps.at(-1)!
  const of = (field: 'loss' | 'tokens_per_s') =>
    steps.reduce((sum, m) => sum + m[field], 0) / steps.length
  const loss = of('loss')
  return {
    ...last,
    loss,
    ppl: Math.exp(loss),
    tokens_per_s: of('tokens_per_s'),
  }
}

/** At most `points` training steps, each the mean of its neighbours. Every validation stays as it was measured. */
export function thin(metrics: readonly Metric[], points: number): Metric[] {
  const clean: Metric[] = []
  for (const metric of metrics) append(clean, metric)
  const train = clean.filter(({ split }) => split === 'train')
  if (train.length <= points) return clean
  const size = Math.ceil(train.length / points)
  const means = Array.from({ length: Math.ceil(train.length / size) }, (_, i) =>
    mean(train.slice(i * size, (i + 1) * size)),
  )
  const val = clean.filter(({ split }) => split === 'val')
  // Stable: a validation comes after the training step it measures.
  return [...means, ...val].sort((a, b) => a.step - b.step)
}
