import { useEffect, useRef, useState } from 'react'
import type { Action, Inspect, InspectLayer } from '../../shared/types'

/** `<|end|>`: the model closes its turn; generation stops there. */
export const END_ID = 50263

/** Shows the whitespace a token carries, so " hola" and "hola" look different. */
export function visible(text: string): string {
  return text.replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '⇥')
}

export type Candidate = {
  id: number
  text: string
  /** Probability over the whole vocabulary at T = 1 (what the model says). */
  p: number
  /** After temperature, renormalized over the candidates shown. */
  pTemp: number
  /** Survives top-k and top-p. */
  kept: boolean
  /** Final probability of being drawn (0 when cut). */
  pFinal: number
}

export type Sampling = { temperature: number; topK: number; topP: number }

/**
 * Temperature, top-k and top-p over the real top logits of the last position.
 * The top list is sorted by logit (desc), so it is also sorted by any
 * temperature-scaled probability.
 */
export function sample(
  top: { id: number; text: string; logit: number; p: number }[],
  s: Sampling,
): Candidate[] {
  if (top.length === 0) return []
  const t = Math.max(s.temperature, 1e-3)
  const max = Math.max(...top.map((c) => c.logit))
  const w = top.map((c) => Math.exp((c.logit - max) / t))
  const z = w.reduce((a, b) => a + b, 0)
  const pTemp = w.map((x) => x / z)
  let cum = 0
  const kept = pTemp.map((p, i) => {
    const inK = i < Math.max(1, s.topK)
    const inP = cum < s.topP || i === 0 // keep tokens until the mass reaches top-p
    cum += p
    return inK && inP
  })
  const zk = pTemp.reduce((a, p, i) => a + (kept[i] ? p : 0), 0)
  return top.map((c, i) => ({
    id: c.id,
    text: c.text,
    p: c.p,
    pTemp: pTemp[i] ?? 0,
    kept: kept[i] ?? false,
    pFinal: kept[i] ? (pTemp[i] ?? 0) / zk : 0,
  }))
}

/** Draws one candidate; `u` in [0, 1). */
export function draw(cands: Candidate[], u: number): Candidate | undefined {
  let acc = 0
  const kept = cands.filter((c) => c.kept)
  for (const c of kept) {
    acc += c.pFinal
    if (u < acc) return c
  }
  return kept.at(-1)
}

/**
 * First layer from which the logit lens already picks the final action, with
 * more than half the probability, and keeps it to the end. `null` if it only
 * settles at the last layer or never does.
 */
export function decidedAt(
  layers: InspectLayer[],
  final: Action,
): number | null {
  let from: number | null = null
  layers.forEach((l, i) => {
    const top = argmax(l.lens_actions)
    const settled = top === final && l.lens_actions[final] > 0.5
    if (!settled) from = null
    else if (from === null) from = i
  })
  return from
}

export function argmax(p: Record<Action, number>): Action {
  return (Object.entries(p) as [Action, number][]).reduce((a, b) =>
    b[1] > a[1] ? b : a,
  )[0]
}

/* ---------- Data: one instrumented pass per request ---------- */

export type InspectStatus = 'idle' | 'loading' | 'done' | 'error'

/** One request to `/api/live/inspect`: the pass, or the reason it failed. */
async function getInspect(
  q: URLSearchParams,
  signal: AbortSignal,
): Promise<{ ok: true; data: Inspect } | { ok: false; error: string }> {
  try {
    const res = await fetch(`/api/live/inspect?${q}`, { signal })
    const body = (await res.json()) as Inspect | { error: string }
    if ('error' in body) return { ok: false, error: body.error }
    if (!res.ok) return { ok: false, error: `HTTP ${res.status}` }
    return { ok: true, data: body }
  } catch (e) {
    return {
      ok: false,
      error:
        e instanceof TypeError
          ? 'no se pudo hablar con el servidor. ¿Está corriendo bun run dev?'
          : e instanceof Error
            ? e.message
            : String(e),
    }
  }
}

/** Fetches `/api/live/inspect`. A new request aborts the previous one. */
export function useInspect() {
  const [data, setData] = useState<Inspect | null>(null)
  const [status, setStatus] = useState<InspectStatus>('idle')
  const [error, setError] = useState<string | null>(null)
  const ctrl = useRef<AbortController | null>(null)

  useEffect(() => () => ctrl.current?.abort(), [])

  const load = async (q: URLSearchParams) => {
    ctrl.current?.abort()
    const c = new AbortController()
    ctrl.current = c
    setStatus('loading')
    setError(null)
    const r = await getInspect(q, c.signal)
    if (c.signal.aborted) return
    if (r.ok) {
      setData(r.data)
      setStatus('done')
    } else {
      setError(r.error)
      setStatus('error')
    }
  }

  return {
    data,
    status,
    error,
    fromPrompt: (run: string, prompt: string) =>
      load(new URLSearchParams({ run, prompt })),
    fromIds: (run: string, ids: number[]) =>
      load(new URLSearchParams({ run, ids: ids.join(',') })),
  }
}

/** A uniform number in [0, 1) for `draw`, from the browser's CSPRNG. */
export function uniform(): number {
  return (crypto.getRandomValues(new Uint32Array(1))[0] ?? 0) / 2 ** 32
}
