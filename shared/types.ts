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

/** Precision/recall de una acción del router (null si no hay predicciones / soporte). */
export type ActionStats = {
  precision: number | null
  recall: number | null
  support: number
}

/**
 * Línea `split: "router"` de `metrics.jsonl` (la escribe `train/sft.py`). `isMetric` la descarta,
 * así que las lecturas actuales no cambian; `loss` es el val loss del paso.
 */
export type RouterMetric = {
  run: string
  step: number
  t: number
  split: 'router'
  loss?: number
  /** Exactitud de la acción elegida en val. */
  acc_action: number
  /** ECE (10 bins) de la probabilidad del router sin calibrar. */
  ece: number
  per_action: Partial<
    Record<'answer' | 'search' | 'execute' | 'abstain', ActionStats>
  >
  /** Temperatura ajustada sobre val y la ECE con ella aplicada. */
  temperature?: number
  ece_calibrated?: number
}

export function isRouterMetric(v: unknown): v is RouterMetric {
  if (typeof v !== 'object' || v === null) return false
  const m = v as Record<string, unknown>
  return (
    m.split === 'router' &&
    typeof m.step === 'number' &&
    typeof m.acc_action === 'number' &&
    typeof m.ece === 'number'
  )
}
