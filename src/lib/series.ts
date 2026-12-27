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

/** Union of all x values, with `null` where a line has no point (spanGaps joins them). */
export function align(
  lines: readonly (readonly [number, number][])[],
): [number[], ...(number | null)[][]] {
  const xs = [...new Set(lines.flatMap((l) => l.map(([x]) => x)))].sort(
    (a, b) => a - b,
  )
  const index = new Map(xs.map((x, i) => [x, i]))
  const ys = lines.map((line) => {
    const col: (number | null)[] = new Array(xs.length).fill(null)
    for (const [x, y] of line) col[index.get(x)!] = y
    return col
  })
  return [xs, ...ys]
}

export function last(metrics: Metric[], split: Split): Metric | undefined {
  for (let i = metrics.length - 1; i >= 0; i--) {
    if (metrics[i]!.split === split) return metrics[i]
  }
  return undefined
}
