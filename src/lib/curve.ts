/** The training lines as a curve that can be read. */
import type { Metric } from '../../shared/types'

export type Field = 'loss' | 'ppl' | 'lr' | 'tokens_per_s'

/** At most `count` points of a field, each the mean of the lines in its stretch. */
export function curve(
  metrics: readonly Metric[],
  field: Field,
  count: number,
): [step: number, value: number][] {
  const train = metrics.filter((m) => m.split === 'train')
  const size = Math.max(1, Math.ceil(train.length / count))
  const out: [number, number][] = []
  for (let i = 0; i < train.length; i += size) {
    const part = train.slice(i, i + size)
    const sum = part.reduce((total, m) => total + m[field], 0)
    out.push([part.at(-1)!.step, sum / part.length])
  }
  return out
}
