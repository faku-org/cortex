import { EmptyState, Tile } from '@wefaber/ui'
import { useEffect, useRef } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'

export type Line = {
  label: string
  /** CSS custom property name of the role colour, e.g. `--accent`. */
  color: string
  /** `[step, value]`, ascending by step. */
  points: [number, number][]
  dashed?: boolean
}

type Props = {
  title: string
  lines: Line[]
  format?: (v: number) => string
  height?: number
  className?: string
}

/** Union of all x values, with `null` where a line has no point (spanGaps joins them). */
function align(lines: Line[]): uPlot.AlignedData {
  const xs = [...new Set(lines.flatMap((l) => l.points.map((p) => p[0])))].sort(
    (a, b) => a - b,
  )
  const index = new Map(xs.map((x, i) => [x, i]))
  const ys = lines.map((l) => {
    const col: (number | null)[] = new Array(xs.length).fill(null)
    for (const [x, y] of l.points) col[index.get(x)!] = y
    return col
  })
  return [xs, ...ys]
}

const css = (name: string) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim()

export function Chart({
  title,
  lines,
  format = String,
  height = 260,
  className = '',
}: Props) {
  const host = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const latest = useRef(lines)
  const hasData = lines.some((l) => l.points.length > 0)
  const structure = lines
    .map((l) => `${l.label}|${l.color}|${l.dashed}`)
    .join(',')

  useEffect(() => {
    const el = host.current
    if (!el || !hasData) return
    const muted = css('--text-muted')
    const grid = css('--border')
    const font = `12px ${css('--font-code') || 'monospace'}`
    const axis = {
      stroke: muted,
      font,
      grid: { stroke: grid, width: 1 },
      ticks: { stroke: grid, width: 1 },
    }
    const u = new uPlot(
      {
        width: el.clientWidth,
        height,
        scales: { x: { time: false } },
        axes: [
          axis,
          { ...axis, values: (_u, vals) => vals.map((v) => format(v)) },
        ],
        series: [
          { label: 'paso' },
          ...latest.current.map((l): uPlot.Series => ({
            label: l.label,
            stroke: css(l.color),
            width: 2,
            dash: l.dashed ? [6, 4] : undefined,
            spanGaps: true,
            points: { show: false },
            value: (_u, v) => (v == null ? '—' : format(v)),
          })),
        ],
        cursor: { drag: { x: true, y: false } },
      },
      align(latest.current),
      el,
    )
    plot.current = u
    const ro = new ResizeObserver(() =>
      u.setSize({ width: el.clientWidth, height }),
    )
    ro.observe(el)
    return () => {
      ro.disconnect()
      u.destroy()
      plot.current = null
    }
    // Rebuild only when the set of lines changes; data goes through setData (latest ref).
  }, [structure, hasData, height, format])

  useEffect(() => {
    latest.current = lines
    plot.current?.setData(align(lines))
  }, [lines])

  return (
    <Tile title={title} className={className}>
      {hasData ? (
        <div ref={host} className="w-full" />
      ) : (
        <EmptyState>
          Todavía no hay datos. Aparecen apenas el entrenador escribe el primer
          paso.
        </EmptyState>
      )}
    </Tile>
  )
}
