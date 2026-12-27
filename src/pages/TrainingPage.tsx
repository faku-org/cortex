import { useEffect, useRef, useState } from 'react'
import type { Metric, RunSummary } from '../../shared/types'
import { CompareScene } from '../components/training/CompareScene'
import { CurveScene } from '../components/training/CurveScene'
import { GainsScene } from '../components/training/GainsScene'
import { MachineScene } from '../components/training/MachineScene'
import { Start } from '../components/training/Start'
import { Header } from '../components/Header'
import { agesOf, contender, type Contender } from '../lib/contender'
import {
  POINTS,
  useGpu,
  useNow,
  useRunsMetrics,
  type Loadable,
} from '../lib/hooks'
import { hrefRun, sceneNow } from '../lib/router'
import { phaseOf } from '../lib/phase'
import { statsOf, until, type Stats } from '../lib/stats'
import { useStage } from '../lib/useStage'
import { useRival } from '../lib/useRival'
import { SCENES, type Scene } from '../orb/scenes'
import type { Showing } from '../orb/stage'

/** How bright the orb with the higher loss is. */
const DIMMED = 0.65
const NO_METRICS: Metric[] = []
const NEVER = Number.POSITIVE_INFINITY
const MENU: Partial<Record<Scene, string>> = {
  curva: 'Curva',
  mejoras: 'Mejoras',
  comparar: 'Comparar',
  maquina: 'Máquina',
}

interface TrainingPageProps {
  /** Null until there is a run. */
  id: string | null
  scene: Scene
  runs: Loadable<RunSummary[]>
}

function problemOf(
  runs: Loadable<RunSummary[]>,
  id: string | null,
  lost: boolean,
): string | null {
  if (runs.state === 'error' || lost)
    return 'No hay conexión con el servidor. Se reintenta solo.'
  if (runs.state === 'loading') return 'Cargando…'
  if (id === null)
    return 'Todavía no hay ningún run. Aparece acá cuando empieza el entrenamiento.'
  if (!runs.data.some((run) => run.id === id)) return `No existe el run ${id}.`
  return null
}

/** Tells of each improvement that comes while the page is open. Null until the first lines: those are no news. */
function useNews(count: number | null, tell: () => void) {
  const seen = useRef<number | null>(null)
  useEffect(() => {
    if (count === null) return
    if (seen.current !== null && count > seen.current) tell()
    seen.current = count
  }, [count, tell])
}

const menuOf = (id: string | null, current: number) =>
  SCENES.flatMap((name, i) => {
    const label = MENU[name]
    return label
      ? [{ href: hrefRun(id, name), label, current: i === current }]
      : []
  })

/** The run on the page: as it is now, and as it was at the chosen moment. */
function useRun(
  id: string | null,
  runs: readonly RunSummary[],
  moment: number | null,
) {
  const { data, status } = useRunsMetrics(id ? [id] : [], POINTS)
  const config = runs.find((run) => run.id === id)?.config ?? null
  const metrics = (id && data[id]) || NO_METRICS
  const latest = statsOf(metrics, config)
  return {
    metrics,
    lost: id !== null && status[id] === 'error' && metrics.length === 0,
    latest,
    stats: moment === null ? latest : statsOf(until(metrics, moment), config),
    parameters: config?.n_params ?? null,
  }
}

interface Shown {
  latest: Stats
  stats: Stats
  rival: Contender | null
  /** When the rival's improvements came. */
  ages: readonly number[]
  live: boolean
}

/** What the orbs show: the one with the lower loss is the brighter. */
function showingOf({ latest, stats, rival, ages, live }: Shown): Showing {
  const theirs = rival?.best?.loss ?? NEVER
  const mine = stats.best?.loss ?? NEVER
  return {
    ages: [ages, agesOf(stats)],
    lit: [theirs <= mine ? 1 : DIMMED, mine <= theirs ? 1 : DIMMED],
    learned: stats.learned,
    progress: latest.progress ?? 1,
    step: latest.step ?? 0,
    live,
  }
}

const levelOf = (rival: Contender | null) =>
  rival?.best
    ? {
        loss: rival.best.loss,
        ppl: rival.best.ppl,
        name: `mejor de ${rival.id}`,
      }
    : null

export function TrainingPage({ id, scene, runs }: TrainingPageProps) {
  const list = runs.state === 'ready' ? runs.data : []
  const now = useNow()
  const gpu = useGpu()
  const [moment, setMoment] = useState<number | null>(null)
  const { metrics, lost, latest, stats, parameters } = useRun(id, list, moment)
  const phase = phaseOf(latest, now)
  const { rival, ages, options, pick } = useRival(id, list, stats.step)
  const [current, setCurrent] = useState(() => SCENES.indexOf(scene))
  const { canvas, page, celebrate } = useStage(
    showingOf({ latest, stats, rival, ages, live: phase === 'live' }),
    (index) => {
      const next = SCENES[index]!
      setCurrent(index)
      // Inicio and Máquina are about now.
      if (next === 'inicio' || next === 'maquina') setMoment(null)
      // The address follows the scroll, without a new entry in the history for every scene that goes by.
      if (id && next !== sceneNow())
        history.replaceState(null, '', hrefRun(id, next))
    },
  )
  const started = metrics.length > 0
  useNews(started ? latest.improvements.length : null, celebrate)

  return (
    <>
      <canvas ref={canvas} className="orb" aria-hidden="true" />
      <Header
        home={hrefRun(id)}
        atHome={current === 0}
        items={menuOf(id, current)}
      />
      <main ref={page}>
        <Start
          id={id}
          problem={problemOf(runs, id, lost)}
          stats={latest}
          phase={phase}
          now={now}
        />
        <CurveScene
          metrics={metrics}
          end={latest.step}
          moment={moment}
          onMoment={setMoment}
          level={levelOf(rival)}
        />
        <GainsScene stats={stats} />
        <CompareScene
          run={contender(id ?? '—', stats, parameters)}
          rival={rival}
          options={options}
          onRival={pick}
        />
        <MachineScene gpu={gpu} stats={latest} />
      </main>
    </>
  )
}
