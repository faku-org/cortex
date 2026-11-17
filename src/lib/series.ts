import type { Metric, Split } from '../../shared/types'

export type Field = 'loss' | 'ppl' | 'lr' | 'tokens_per_s' | 'vram_gb'

export function points(
  metrics: Metric[],
  split: Split,
  field: Field,
): [number, number][] {
  const out: [number, number][] = []
  for (const m of metrics) {
    if (m.split === split && Number.isFinite(m[field])) {
      out.push([m.step, m[field]])
    }
  }
  return out
}

export function last(metrics: Metric[], split: Split): Metric | undefined {
  for (let i = metrics.length - 1; i >= 0; i--) {
    if (metrics[i]!.split === split) return metrics[i]
  }
  return undefined
}
