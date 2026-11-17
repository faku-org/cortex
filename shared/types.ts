/** Data contract written by the trainer (train/) and read by the server and the UI. */
export type Split = 'train' | 'val'

export type Metric = {
  run: string
  step: number
  /** Unix seconds. */
  t: number
  split: Split
  loss: number
  ppl: number
  lr: number
  tokens_per_s: number
  vram_gb: number
}

/** `runs/<id>/config.json`: hyperparameters plus `n_params`; extra keys are allowed. */
export type RunConfig = { n_params?: number } & Record<string, unknown>

export type RunSummary = {
  id: string
  config: RunConfig | null
  /** Number of metric lines. */
  points: number
  lastStep: number | null
  /** Unix seconds of the last metric, or null if none. */
  lastT: number | null
  /** File mtime in unix seconds, for ordering. */
  updatedAt: number
}

export function isMetric(v: unknown): v is Metric {
  if (typeof v !== 'object' || v === null) return false
  const m = v as Record<string, unknown>
  return (
    typeof m.step === 'number' &&
    typeof m.loss === 'number' &&
    (m.split === 'train' || m.split === 'val')
  )
}
