import { describe, expect, test } from 'bun:test'
import { type Eval, figures } from './ready'

const measured = (run: string, over: Partial<Eval['overall']> = {}): Eval => ({
  run,
  mode: 'router',
  test: '../data-gen/out-v2/test.jsonl',
  overall: {
    n: 600,
    acc_action: 0.86666,
    abstain_correct: 0.89444,
    hallucination_rate: 0.08833,
    per_action: {
      answer: { precision: 0.5094 },
      search: { precision: 0.4384 },
      execute: { precision: 1 },
      abstain: { precision: 0.9253 },
    },
    ...over,
  },
  by_family: { codemode: { accuracy: 0.62 } },
})

const evals = {
  base: measured('v2'),
  copy: { ...measured('v2'), by_family: { codemode: { accuracy: 0.92 } } },
  check: measured('v2', { abstain_correct: 0.96111 }),
  both: { ...measured('v2'), test: 'data-gen\\out-v2\\test.jsonl' },
  baseline: measured('plain', { hallucination_rate: 0.68166 }),
}

describe('figures', () => {
  test('turns the evals of a run into what the page shows', () => {
    const data = figures('v2', 'docs/results-2026-12-27.md', evals)
    expect(data.date).toBe('2026-12-27')
    expect(data.action).toBe(86.7)
    expect(data.precision).toEqual({
      answer: 51,
      search: 44,
      execute: 100,
      abstain: 93,
    })
    expect(data.rules).toEqual({
      names: { before: 62, after: 92 },
      other: { before: 89.4, after: 96.1 },
      tools: { before: 68.2, after: 8.8 },
    })
  })

  test('refuses evals that cannot be compared', () => {
    expect(() =>
      figures('v2', 'docs/results-2026-12-27.md', {
        ...evals,
        baseline: measured('plain', { n: 160 }),
      }),
    ).toThrow('different test set')
    expect(() => figures('v3', 'docs/results-2026-12-27.md', evals)).toThrow(
      'belongs to v2',
    )
  })
})
