/** The run as steps for the diagram: pure, no DOM, so it can be tested under bun. */
import type { Action, LiveCard, LiveEvent } from '../../shared/types'

/* ---------- Trace: the run as a list of steps the diagram draws ---------- */

export type Step =
  | { kind: 'question'; prompt: string }
  | {
      kind: 'decide'
      probs: Record<Action, number>
      action: Action
      temperature: number
    }
  | {
      kind: 'search'
      n: number
      query: string
      copy: boolean
      check: boolean
      cards: LiveCard[] | null
      notFound: boolean
    }
  | {
      kind: 'next'
      pExecute: number
      pAnswer: number
      choice: 'execute' | 'answer'
    }
  | {
      kind: 'execute'
      n: number
      code: string
      copy: boolean
      valid: boolean | null
      validError: string | null
      ran: { ok: boolean; result: unknown; error: string | null } | null
    }
  | { kind: 'answer'; text: string }
  | {
      kind: 'outcome'
      action: Action
      final: string | null
      notFound: boolean
      invalidScript: boolean
      execError: boolean
      error: string | null
    }

export type Trace = {
  run: string | null
  graph: string | null
  copyCheck: boolean
  device: string | null
  loading: boolean
  steps: Step[]
  done: boolean
  seconds: number | null
  error: string | null
}

export const emptyTrace: Trace = {
  run: null,
  graph: null,
  copyCheck: false,
  device: null,
  loading: false,
  steps: [],
  done: false,
  seconds: null,
  error: null,
}

/** Replaces the last step if it has `kind`; otherwise leaves the trace as is. */
function patchLast<K extends Step['kind']>(
  steps: Step[],
  kind: K,
  f: (s: Extract<Step, { kind: K }>) => Step,
): Step[] {
  for (let i = steps.length - 1; i >= 0; i--) {
    const s = steps[i]
    if (s?.kind === kind) {
      const out = steps.slice()
      out[i] = f(s as Extract<Step, { kind: K }>)
      return out
    }
  }
  return steps
}

const STREAMING = new Set<Step['kind']>(['search', 'execute', 'answer'])

/** Folds one event into the trace. Pure, so it can be tested and replayed. */
export function reduceTrace(t: Trace, ev: LiveEvent): Trace {
  switch (ev.type) {
    case 'loading':
      return { ...t, loading: true }
    case 'start':
      return {
        ...emptyTrace,
        run: ev.run,
        graph: ev.graph,
        copyCheck: ev.copy_check,
        device: ev.device,
        steps: [{ kind: 'question', prompt: ev.prompt }],
      }
    case 'route':
      return {
        ...t,
        loading: false,
        steps: [
          ...t.steps,
          {
            kind: 'decide',
            probs: ev.probs,
            action: ev.action,
            temperature: ev.temperature,
          },
        ],
      }
    case 'call': {
      const step: Step | null =
        ev.action === 'search'
          ? {
              kind: 'search',
              n: ev.n,
              query: '',
              copy: ev.copy,
              check: false,
              cards: null,
              notFound: false,
            }
          : ev.action === 'execute'
            ? {
                kind: 'execute',
                n: ev.n,
                code: '',
                copy: ev.copy,
                valid: null,
                validError: null,
                ran: null,
              }
            : ev.action === 'answer'
              ? { kind: 'answer', text: '' }
              : null
      return step ? { ...t, steps: [...t.steps, step] } : t
    }
    case 'token': {
      const last = t.steps.at(-1)
      if (!last || !STREAMING.has(last.kind)) return t
      const steps = t.steps.slice(0, -1)
      if (last.kind === 'search') steps.push({ ...last, query: ev.text })
      else if (last.kind === 'execute') steps.push({ ...last, code: ev.text })
      else if (last.kind === 'answer') steps.push({ ...last, text: ev.text })
      return { ...t, steps }
    }
    case 'search':
      return {
        ...t,
        steps: patchLast(t.steps, 'search', (s) => ({
          ...s,
          query: ev.query,
          check: ev.check,
          cards: ev.cards,
          notFound: ev.not_found,
        })),
      }
    case 'validate':
      return {
        ...t,
        steps: patchLast(t.steps, 'execute', (s) => ({
          ...s,
          valid: ev.ok,
          validError: ev.error,
        })),
      }
    case 'exec':
      return {
        ...t,
        steps: patchLast(t.steps, 'execute', (s) => ({
          ...s,
          ran: { ok: ev.ok, result: ev.result, error: ev.error },
        })),
      }
    case 'next':
      return {
        ...t,
        steps: [
          ...t.steps,
          {
            kind: 'next',
            pExecute: ev.p_execute,
            pAnswer: ev.p_answer,
            choice: ev.choice,
          },
        ],
      }
    case 'answering':
      return { ...t, steps: [...t.steps, { kind: 'answer', text: '' }] }
    case 'final': {
      // a direct answer already streamed its text; after a chain the answer step holds it too
      const steps = ev.final
        ? patchLast(t.steps, 'answer', (s) => ({ ...s, text: ev.final ?? '' }))
        : t.steps
      return {
        ...t,
        steps: [
          ...steps,
          {
            kind: 'outcome',
            action: ev.final_action,
            final: ev.final,
            notFound: ev.not_found,
            invalidScript: ev.invalid_script,
            execError: ev.exec_error,
            error: ev.error,
          },
        ],
      }
    }
    case 'done':
      return { ...t, done: true, seconds: ev.seconds }
    case 'error':
      return { ...t, done: true, loading: false, error: ev.message }
    case 'inspect': // only from /api/live/inspect, never in a run's stream
      return t
  }
}

/* ---------- Playback ---------- */

export type Speed = 'real' | 'lenta'

/** Delay before showing an event: tokens type out, steps pause so they can be read. */
export function delayFor(ev: LiveEvent, speed: Speed): number {
  if (speed === 'real') return 0
  if (ev.type === 'token') return 35
  if (ev.type === 'loading' || ev.type === 'start' || ev.type === 'done')
    return 0
  return 900
}
