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

/** What the graphics card says about itself. Null where it does not report it. */
export type GpuState = {
  name: string
  /** °C. */
  temperature: number | null
  watts: number | null
  wattsLimit: number | null
  /** Percent of the time it was busy. */
  use: number | null
  /** MiB. */
  memoryUsed: number | null
  memoryTotal: number | null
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

/* ---------- Live view: one router run, step by step (train/live.py) ---------- */

export type Action = 'answer' | 'search' | 'execute' | 'abstain'

export type LiveCard = {
  id: string
  label: string
  content: string
  score: number
}

/** Events of one run, in order. `id` (the request) is stripped by the server. */
export type LiveEvent =
  | { type: 'loading'; run: string }
  | {
      type: 'start'
      run: string
      prompt: string
      graph: string
      copy_check: boolean
      temperature: number
      device: string
    }
  | {
      type: 'route'
      probs: Record<Action, number>
      action: Action
      temperature: number
    }
  | { type: 'call'; n: number; action: Action; copy: boolean }
  | { type: 'token'; text: string }
  | {
      type: 'search'
      query: string
      entity: string
      check: boolean
      not_found: boolean
      cards: LiveCard[]
    }
  | { type: 'validate'; ok: boolean; error: string | null }
  | { type: 'exec'; ok: boolean; result: unknown; error: string | null }
  | {
      type: 'next'
      p_execute: number
      p_answer: number
      choice: 'execute' | 'answer'
    }
  | { type: 'answering' }
  | {
      type: 'final'
      outcome: string
      final_action: Action
      final: string | null
      not_found: boolean
      invalid_script: boolean
      exec_error: boolean
      error: string | null
    }
  | { type: 'done'; seconds: number }
  | { type: 'error'; message: string }
  | ({ type: 'inspect' } & Inspect)

/* ---------- Inside view: one instrumented forward pass (train/internals.py) ---------- */

export type InspectToken = { id: number; text: string; special: boolean }
export type TokenProb = { id: number; text: string; p: number }

export type InspectLayer = {
  /** Mean over heads, T x T (last `MAX_ATTN` positions, see `attn_offset`). */
  attn_mean: number[][]
  /** Per head, attention from the last position over every position. */
  attn_heads_last: number[][]
  /** How much attention and MLP add to the residual at the last position. */
  attn_norm: number
  mlp_norm: number
  resid_norm: number
  /** Logit lens: ln_f + head over this layer's residual. */
  lens_top: TokenProb[]
  lens_actions: Record<Action, number>
}

export type Inspect = {
  run: string
  device: string
  tokens: InspectToken[]
  context: number
  n_layer: number
  n_head: number
  attn_offset: number
  embeddings: {
    /** First token index covered by `sim`, `neighbors`, `vec`. */
    offset: number
    tok_norm: number[]
    pos_norm: number[]
    sim: number[][]
    neighbors: { id: number; text: string; cos: number }[][]
    vec: number[][]
    dim: number
  }
  layers: InspectLayer[]
  next: {
    top: (TokenProb & { logit: number })[]
    entropy: number
  }
  route: {
    temperature: number
    probs: Record<Action, number>
    raw_logits: Record<Action, number>
  }
  ms: number
}

/** A run that can be driven live: has `ckpt/best.pt` and `calibration.json`. */
export type LiveModel = { id: string; graph: 'reglas' | 'general' }

/** A ready-made question from a test set, with what the right outcome is. */
export type LiveExample = {
  group: string
  prompt: string
  /** Expected final value, or null when the right move is to abstain. */
  expected: string | null
}
