import { isMetric, type Metric } from '../shared/types'

/**
 * Splits a chunk into complete lines. The trailing fragment (no newline yet)
 * is returned as `rest` so a half-written line is never parsed.
 */
export function splitLines(buf: string): { lines: string[]; rest: string } {
  const i = buf.lastIndexOf('\n')
  if (i === -1) return { lines: [], rest: buf }
  return {
    lines: buf.slice(0, i).split('\n'),
    rest: buf.slice(i + 1),
  }
}

/** Parses metric lines, skipping blanks and anything that is not a metric. */
export function parseMetrics(lines: string[]): Metric[] {
  const out: Metric[] = []
  for (const raw of lines) {
    const line = raw.trim()
    if (!line) continue
    try {
      const v: unknown = JSON.parse(line)
      if (isMetric(v)) out.push(v)
    } catch {
      // corrupt line: skip
    }
  }
  return out
}
