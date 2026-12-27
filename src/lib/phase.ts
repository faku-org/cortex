/** What a run is doing now. */
import type { Stats } from './stats'

export type Phase = 'empty' | 'live' | 'done' | 'stopped'

/** Seconds without a line before a run counts as stopped: a validation with its checkpoint takes about ten. */
const QUIET = 30

export function phaseOf(stats: Stats, now: number): Phase {
  if (stats.lastT === null) return 'empty'
  if (stats.maxSteps !== null && stats.step >= stats.maxSteps) return 'done'
  return now - stats.lastT < QUIET ? 'live' : 'stopped'
}
