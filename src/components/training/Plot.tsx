import { useEffect, useRef } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { colourOf, fontOf, useTheme } from '../../lib/colour'
import { align } from '../../lib/series'

type Points = [step: number, value: number][]

export interface PlotData {
  train: Points
  /** Each validation, as it was measured. */
  val: Points
  /** Values from another run, drawn as a level line with its name. */
  level: { value: number; name: string } | null
}

interface PlotProps extends PlotData {
  label: string
  format: (value: number) => string
  /** Equal steps down the chart are equal ratios: a loss falls fast at first and slowly for hours. */
  logarithmic: boolean
  /** Marked by a vertical line. */
  step: number
  onHover: (step: number | null) => void
  onPick: (step: number) => void
}

/** Pixels for the numbers on the left, in step with .moment in styles/scenes.css. */
const AXIS = 64
const TICKS = [1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 8, 12]
const LADDER = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5].flatMap((power) =>
  TICKS.slice(0, -1).map((tick) => tick * 10 ** power),
)
/** Least pixels between two numbers on the left. */
const GAP = 30

/** The rungs that fall in the scale and do not touch each other. */
function rungs(plot: uPlot, _axis: number, low: number, high: number) {
  const chosen: number[] = []
  let last = Number.POSITIVE_INFINITY
  for (const value of LADDER) {
    if (value < low || value > high) continue
    const y = plot.valToPos(value, 'y')
    if (last - y < GAP) continue
    chosen.push(value)
    last = y
  }
  return chosen
}

/** The props of the last render, for what uPlot calls later. */
type Latest = { readonly current: PlotProps }

interface Inks {
  ink: string
  soft: string
  line: string
  ground: string
  font: string
}

function inksOf(el: HTMLElement): Inks {
  const [ink, soft, line, ground] = [
    '--ink',
    '--ink-soft',
    '--line',
    '--ground',
  ].map((role) => colourOf(el, role)) as [string, string, string, string]
  return { ink, soft, line, ground, font: fontOf(el) }
}

/** What uPlot has no series for: the level of the other run and the moment on the page. */
function drawMarks(u: uPlot, props: PlotProps, { ink, ground, font }: Inks) {
  const { ctx, bbox } = u
  const { level, step } = props
  const ratio = devicePixelRatio
  ctx.save()
  ctx.lineWidth = ratio
  ctx.strokeStyle = ink
  ctx.fillStyle = ink
  if (level) {
    const y = u.valToPos(level.value, 'y', true)
    ctx.setLineDash([6 * ratio, 5 * ratio])
    ctx.beginPath()
    ctx.moveTo(bbox.left, y)
    ctx.lineTo(bbox.left + bbox.width, y)
    ctx.stroke()
    ctx.font = `${13 * ratio}px ${font}`
    ctx.textBaseline = 'top'
    ctx.textAlign = 'left'
    // The lines pass behind the name.
    ctx.lineWidth = 5 * ratio
    ctx.lineJoin = 'round'
    ctx.setLineDash([])
    ctx.strokeStyle = ground
    ctx.strokeText(level.name, bbox.left + 8 * ratio, y + 6 * ratio)
    ctx.fillText(level.name, bbox.left + 8 * ratio, y + 6 * ratio)
  }
  const x = u.valToPos(step, 'x', true)
  ctx.lineWidth = ratio
  ctx.strokeStyle = ink
  ctx.setLineDash([])
  ctx.beginPath()
  ctx.moveTo(x, bbox.top)
  ctx.lineTo(x, bbox.top + bbox.height)
  ctx.stroke()
  ctx.restore()
}

/** The step under the pointer. */
const stepAt = (u: uPlot) => {
  const { left } = u.cursor
  return left === undefined || left < 0 ? null : u.posToVal(left, 'x')
}

/** The loss of the other run has to fit too. */
const rangeOf =
  (latest: Latest, logarithmic: boolean): uPlot.Range.Function =>
  (_u, low, high) => {
    const { level } = latest.current
    const bottom = Math.min(low, level?.value ?? low)
    return logarithmic ? [bottom * 0.86, high * 1.04] : [0, high * 1.06]
  }

function axesOf(latest: Latest, logarithmic: boolean, inks: Inks) {
  const axis: uPlot.Axis = {
    stroke: inks.soft,
    font: `13px ${inks.font}`,
    grid: { stroke: inks.line, width: 1 },
    ticks: { show: false },
  }
  const steps: uPlot.Axis = {
    ...axis,
    grid: { show: false },
    size: 30,
    space: 90,
    values: (_u, steps) => steps.map((value) => value.toLocaleString('es-UY')),
  }
  const values: uPlot.Axis = {
    ...axis,
    size: AXIS,
    values: (_u, values) => values.map((value) => latest.current.format(value)),
    ...(logarithmic && { splits: rungs, filter: (_u, all) => all }),
  }
  return [steps, values]
}

function createPlot(el: HTMLElement, latest: Latest, logarithmic: boolean) {
  const inks = inksOf(el)
  return new uPlot(
    {
      width: el.clientWidth,
      height: el.clientHeight,
      padding: [10, 22, 0, 0],
      legend: { show: false },
      scales: {
        x: { time: false },
        y: {
          distr: logarithmic ? 3 : 1,
          range: rangeOf(latest, logarithmic),
        },
      },
      axes: axesOf(latest, logarithmic, inks),
      series: [
        {},
        {
          stroke: inks.soft,
          width: 1,
          spanGaps: true,
          points: { show: false },
        },
        {
          stroke: inks.ink,
          width: 2,
          spanGaps: true,
          // Only while they do not touch each other.
          points: {
            show: (u) => u.over.clientWidth > latest.current.val.length * 10,
            size: 6,
            width: 1.5,
            fill: inks.ground,
          },
        },
      ],
      cursor: {
        drag: { x: false, y: false },
        y: false,
        points: { show: false },
      },
      hooks: {
        draw: [(u) => drawMarks(u, latest.current, inks)],
        setCursor: [(u) => latest.current.onHover(stepAt(u))],
      },
    },
    alignData(latest.current),
    el,
  )
}

const alignData = ({ train, val }: PlotData) => align([train, val])

/** The curve, in ink: the colour stays in the orb. */
export function Plot(props: PlotProps) {
  const { label, format, logarithmic, step } = props
  const host = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const latest = useRef(props)
  const theme = useTheme()

  useEffect(() => {
    latest.current = props
    plot.current?.setData(alignData(props))
  }, [props])

  useEffect(() => {
    const el = host.current!
    const u = createPlot(el, latest, logarithmic)
    plot.current = u
    const pick = () => {
      const at = stepAt(u)
      if (at !== null) latest.current.onPick(at)
    }
    u.over.addEventListener('click', pick)
    const sizes = new ResizeObserver(() =>
      u.setSize({ width: el.clientWidth, height: el.clientHeight }),
    )
    sizes.observe(el)
    return () => {
      sizes.disconnect()
      u.destroy()
      plot.current = null
    }
  }, [theme, logarithmic])

  return (
    <div
      ref={host}
      className="plot"
      role="img"
      aria-label={`${label} por paso. En el paso ${Math.round(step)}: ${format(
        props.val.findLast(([at]) => at <= step)?.[1] ??
          props.train.findLast(([at]) => at <= step)?.[1] ??
          Number.NaN,
      )}.`}
    />
  )
}
