/**
 * The first full training. Its metrics.jsonl is not on this machine, so only what docs/results-2026-11-17.md says of it
 * is here. If the run shows up in runs/, that is used instead.
 */
import type { RunConfig } from '../../shared/types'

export const REFERENCE = {
  id: 'base-125m-v1',
  parameters: 124_000_000,
  tokens: 474_000_000,
  steps: 28_930,
  /** GPT-2's words, rounded up as train/ does. */
  vocabulary: 50_304,
  best: { step: 25_500, loss: 1.32, ppl: 3.75 },
  source: 'docs/results-2026-11-17.md',
}

export const REFERENCE_CONFIG: RunConfig = {
  data: { dataset: 'roneneldan/TinyStories' },
}

const datasetOf = (config: RunConfig | null) =>
  (config?.data as { dataset?: unknown } | undefined)?.dataset

/** A loss only says something next to another one on the same text. */
export const comparable = (a: RunConfig | null, b: RunConfig | null) =>
  datasetOf(a) === datasetOf(b)
