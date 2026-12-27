import { describe, expect, test } from 'bun:test'
import { append, thin } from './history'
import type { Metric, Split } from './types'

const m = (step: number, split: Split = 'train', loss = step): Metric => ({
  run: 'a',
  step,
  t: step,
  split,
  loss,
  ppl: Math.exp(loss),
  lr: 1,
  tokens_per_s: 100,
  vram_gb: 1,
})
const steps = (list: Metric[]) => list.map(({ step, split }) => split + step)

describe('append', () => {
  test('a resumed run replaces the steps it repeats', () => {
    const list: Metric[] = []
    for (const next of [m(1), m(2), m(2, 'val'), m(3), m(2), m(2, 'val'), m(3)])
      append(list, next)
    expect(steps(list)).toEqual(['train1', 'train2', 'val2', 'train3'])
  })
})

describe('thin', () => {
  test('a short history goes through as it is', () => {
    const short = [m(1), m(1, 'val'), m(2)]
    expect(thin(short, 2)).toEqual(short)
  })
  test('training becomes means, validations stay untouched', () => {
    const long = [m(1), m(2), m(3), m(3, 'val', 0.5), m(4), m(5)]
    const out = thin(long, 3)
    expect(steps(out)).toEqual(['train2', 'val3', 'train4', 'train5'])
    expect(out.map(({ loss }) => loss)).toEqual([1.5, 0.5, 3.5, 5])
    expect(out[0]!.ppl).toBeCloseTo(Math.exp(1.5))
  })
})
