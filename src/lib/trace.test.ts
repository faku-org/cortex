import { describe, expect, test } from 'bun:test'
import type { LiveEvent } from '../../shared/types'
import { delayFor, emptyTrace, reduceTrace } from './trace'

const play = (evs: LiveEvent[]) => evs.reduce(reduceTrace, emptyTrace)

const start: LiveEvent = {
  type: 'start',
  run: 'rules-ref-v1',
  prompt: 'Aplicá la operación glomaglata a 30 y 59.',
  graph: 'reglas',
  copy_check: true,
  temperature: 2.6,
  device: 'cuda',
}
const route = (action: 'search' | 'answer' | 'execute'): LiveEvent => ({
  type: 'route',
  probs: { answer: 0.02, search: 0.95, execute: 0.02, abstain: 0.01 },
  action,
  temperature: 2.6,
})

describe('reduceTrace', () => {
  test('search -> execute -> answer, as live.py emits it', () => {
    const t = play([
      { type: 'loading', run: 'rules-ref-v1' },
      start,
      route('search'),
      { type: 'call', n: 1, action: 'search', copy: true },
      { type: 'token', text: 'glo' },
      { type: 'token', text: 'glomaglata' },
      {
        type: 'search',
        query: 'glomaglata',
        entity: 'glomaglata',
        check: true,
        not_found: false,
        cards: [
          {
            id: 'rule.glomaglata',
            label: 'g',
            content: '(2a+b+3) mod 8',
            score: 9,
          },
        ],
      },
      { type: 'next', p_execute: 0.98, p_answer: 0.02, choice: 'execute' },
      { type: 'call', n: 2, action: 'execute', copy: true },
      { type: 'token', text: 'return 1' },
      { type: 'validate', ok: true, error: null },
      { type: 'exec', ok: true, result: 2, error: null },
      { type: 'next', p_execute: 0.05, p_answer: 0.95, choice: 'answer' },
      { type: 'answering' },
      { type: 'token', text: '2' },
      {
        type: 'final',
        outcome: 'search',
        final_action: 'execute',
        final: '2',
        not_found: false,
        invalid_script: false,
        exec_error: false,
        error: null,
      },
      { type: 'done', seconds: 1 },
    ])
    expect(t.steps.map((s) => s.kind)).toEqual([
      'question',
      'decide',
      'search',
      'next',
      'execute',
      'next',
      'answer',
      'outcome',
    ])
    const search = t.steps[2]
    expect(search?.kind === 'search' && search.cards?.length).toBe(1)
    const exec = t.steps[4]
    expect(exec?.kind === 'execute' && exec.code).toBe('return 1')
    expect(exec?.kind === 'execute' && exec.ran?.result).toBe(2)
    expect(t.done && t.seconds === 1 && !t.loading).toBe(true)
  })

  test('search-check cuts the run: not found, abstains, no answer step', () => {
    const t = play([
      start,
      route('search'),
      { type: 'call', n: 1, action: 'search', copy: true },
      {
        type: 'search',
        query: 'zorblat',
        entity: 'zorblat',
        check: true,
        not_found: true,
        cards: [],
      },
      {
        type: 'final',
        outcome: 'abstain',
        final_action: 'abstain',
        final: null,
        not_found: true,
        invalid_script: false,
        exec_error: false,
        error: null,
      },
    ])
    expect(t.steps.map((s) => s.kind)).toEqual([
      'question',
      'decide',
      'search',
      'outcome',
    ])
    const out = t.steps.at(-1)
    expect(out?.kind === 'outcome' && out.notFound).toBe(true)
  })

  test('a direct answer streams into one answer step', () => {
    const t = play([
      start,
      route('answer'),
      { type: 'call', n: 1, action: 'answer', copy: false },
      { type: 'token', text: '19' },
      { type: 'token', text: '1906' },
    ])
    const last = t.steps.at(-1)
    expect(last?.kind === 'answer' && last.text).toBe('1906')
  })

  test('a token with no streaming step is ignored; error ends the run', () => {
    const t = play([start, { type: 'token', text: 'x' }])
    expect(t.steps).toHaveLength(1)
    const e = reduceTrace(t, { type: 'error', message: 'boom' })
    expect(e.done && e.error).toBe('boom')
  })
})

test('delayFor: real is immediate, lenta types tokens and pauses on steps', () => {
  expect(delayFor({ type: 'answering' }, 'real')).toBe(0)
  expect(delayFor({ type: 'token', text: 'a' }, 'lenta')).toBeLessThan(100)
  expect(delayFor({ type: 'answering' }, 'lenta')).toBeGreaterThan(300)
})
