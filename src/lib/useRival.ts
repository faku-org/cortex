import { useState } from 'react'
import type { Metric, RunSummary } from '../../shared/types'
import { agesOf, contender, type Contender } from './contender'
import { POINTS, useRunsMetrics } from './hooks'
import { comparable, REFERENCE, REFERENCE_CONFIG } from './reference'
import { statsOf, until } from './stats'

interface Rival {
  rival: Contender | null
  /** When its improvements came, for its orb. */
  ages: readonly number[]
  /** What the run can be compared with: only what was trained on the same text. */
  options: readonly string[]
  pick: (id: string) => void
}

function candidates(id: string | null, runs: readonly RunSummary[]) {
  const config = runs.find((run) => run.id === id)?.config ?? null
  const others = runs.filter(
    (run) => run.id !== id && comparable(run.config, config),
  )
  const documented =
    id !== REFERENCE.id &&
    !others.some((run) => run.id === REFERENCE.id) &&
    comparable(REFERENCE_CONFIG, config)
  const options = others.map((run) => run.id)
  if (documented) options.unshift(REFERENCE.id)
  return { others, documented, options }
}

function measuredRival(
  { id, config }: RunSummary,
  lines: Metric[],
  step: number,
) {
  const stats = statsOf(lines, config)
  const sameStep = statsOf(until(lines, step), null).best?.loss ?? null
  const rival = { ...contender(id, stats, config?.n_params ?? null), sameStep }
  return { rival, ages: agesOf(stats) }
}

/** The run that the one on the page is compared with, at any step of it. */
export function useRival(
  id: string | null,
  runs: readonly RunSummary[],
  step: number,
): Rival {
  const [picked, pick] = useState<string | null>(null)
  const { others, documented, options } = candidates(id, runs)
  const chosen = picked && options.includes(picked) ? picked : options[0]
  const measured = others.find((run) => run.id === chosen)
  const { data } = useRunsMetrics(measured ? [measured.id] : [], POINTS)

  if (measured) {
    const { rival, ages } = measuredRival(
      measured,
      data[measured.id] ?? [],
      step,
    )
    return { rival, ages, options, pick }
  }
  if (!documented) return { rival: null, ages: [], options, pick }
  return {
    rival: { ...REFERENCE, documented: true },
    ages: [REFERENCE.best.step / REFERENCE.steps],
    options,
    pick,
  }
}
