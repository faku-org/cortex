import { EmptyState, Tile } from '@wefaber/ui'
import { useEffect, useRef } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { colourOf, fontOf, useTheme } from '../lib/colour'
import { align } from '../lib/series'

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

function createChart(
  el: HTMLElement,
  lines: Line[],
  format: (v: number) => string,
  height: number,
) {
  const muted = colourOf(el, '--text-muted')
  const grid = colourOf(el, '--border')
  const font = `12px ${fontOf(el)}`
  const axis = {
    stroke: muted,
    font,
    grid: { stroke: grid, width: 1 },
    ticks: { stroke: grid, width: 1 },
  }
  return new uPlot(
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
        ...lines.map((l): uPlot.Series => ({
          label: l.label,
          stroke: colourOf(el, l.color),
          width: 2,
          dash: l.dashed ? [6, 4] : undefined,
          spanGaps: true,
          points: { show: false },
          value: (_u, v) => (v == null ? '—' : format(v)),
        })),
      ],
      cursor: { drag: { x: true, y: false } },
    },
    align(lines.map((l) => l.points)),
    el,
  )
}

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
  const theme = useTheme()
  const hasData = lines.some((l) => l.points.length > 0)
  const structure = lines
    .map((l) => `${l.label}|${l.color}|${l.dashed}`)
    .join(',')

  useEffect(() => {
    const el = host.current
    if (!el || !hasData) return
    const u = createChart(el, latest.current, format, height)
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
    // Rebuild only when the set of lines or the theme changes; data goes through setData (latest ref).
  }, [structure, hasData, height, format, theme])

  useEffect(() => {
    latest.current = lines
    plot.current?.setData(align(lines.map((l) => l.points)))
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
