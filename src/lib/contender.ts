/** One of the two runs in Comparar. */
import type { Stats } from './stats'

export interface Contender {
  id: string
  parameters: number | null
  tokens: number | null
  steps: number
  best: { step: number; loss: number; ppl: number } | null
  /** Its best validation up to the step of the run on the page. Undefined when it has no curve. */
  sameStep?: number | null
  /** Its numbers come from a document and have two decimals. */
  documented?: boolean
}

export const contender = (
  id: string,
  stats: Stats,
  parameters: number | null,
): Contender => ({
  id,
  parameters,
  tokens: stats.tokens,
  steps: stats.step,
  best: stats.best,
})

/** When each improvement came, as part of the whole training. */
export const agesOf = ({ improvements, maxSteps, step }: Stats) =>
  improvements.map((one) => one.step / (maxSteps ?? Math.max(step, 1)))
