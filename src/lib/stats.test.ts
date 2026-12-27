import { describe, expect, test } from 'bun:test'
import type { Metric, Split } from '../../shared/types'
import { curve } from './curve'
import { phaseOf } from './phase'
import { improvementsOf, lately, statsOf, until } from './stats'

const m = (
  step: number,
  loss: number,
  split: Split = 'train',
  t = 1000 + step,
): Metric => ({
  run: 'a',
  step,
  t,
  split,
  loss,
  ppl: Math.exp(loss),
  lr: 1e-4,
  tokens_per_s: 500,
  vram_gb: 7,
})
const CONFIG = {
  model: { vocab_size: 50304 },
  train: { max_steps: 100 },
  tokens_per_step: 10,
}

describe('improvementsOf', () => {
  test('only the validations that beat all the earlier ones', () => {
    const list = [m(1, 9), m(5, 3, 'val'), m(10, 3.2, 'val'), m(15, 2, 'val')]
    expect(improvementsOf(list).map(({ step, from }) => [step, from])).toEqual([
      [5, null],
      [15, 3],
    ])
  })
})

describe('statsOf', () => {
  test('nothing written yet', () => {
    const stats = statsOf([], null)
    expect(stats.best).toBeNull()
    expect(stats.secondsLeft).toBeNull()
    expect(stats.learned).toBe(0)
    expect(phaseOf(stats, 0)).toBe('empty')
  })

  test('progress, tokens and time left', () => {
    const list = Array.from({ length: 20 }, (_, i) => m(i + 1, 5))
    const stats = statsOf(list, CONFIG)
    expect(stats.progress).toBe(0.2)
    expect(stats.tokens).toBe(200)
    expect(stats.secondsLeft).toBeCloseTo(80)
  })

  test('a stop is not work, and does not slow the estimate down', () => {
    const before = Array.from({ length: 10 }, (_, i) => m(i + 1, 5))
    const after = Array.from({ length: 10 }, (_, i) =>
      m(i + 11, 5, 'train', 9000 + i),
    )
    const stats = statsOf([...before, ...after], CONFIG)
    expect(stats.pauses.map(({ step }) => step)).toEqual([10])
    expect(stats.activeSeconds).toBeCloseTo(18)
    expect(stats.secondsLeft).toBeCloseTo(80)
  })

  test('learned goes from 0 for guessing to 1 for a loss of 1', () => {
    expect(statsOf([m(1, Math.log(50304))], CONFIG).learned).toBeCloseTo(0)
    expect(statsOf([m(1, 1)], CONFIG).learned).toBeCloseTo(1)
  })
})

test('phaseOf tells a run that ended from one that was cut', () => {
  expect(phaseOf(statsOf([m(100, 1)], CONFIG), 9999)).toBe('done')
  expect(phaseOf(statsOf([m(50, 1)], CONFIG), 1055)).toBe('live')
  expect(phaseOf(statsOf([m(50, 1)], CONFIG), 9999)).toBe('stopped')
})

test('until looks at a past moment', () => {
  const list = [m(5, 3, 'val'), m(10, 2, 'val'), m(15, 1, 'val')]
  expect(until(list, 10)).toHaveLength(2)
  expect(until(list, null)).toBe(list)
})

test('lately compares the best now with the best before', () => {
  const stats = statsOf([m(5, 3, 'val'), m(20, 2, 'val')], CONFIG)
  expect(lately(stats, 10)).toBeCloseTo(1)
  expect(lately(stats, 50)).toBeNull()
})

test('curve keeps the end of every stretch', () => {
  const list = [m(1, 4), m(2, 2), m(3, 6), m(3, 9, 'val')]
  expect(curve(list, 'loss', 2)).toEqual([
    [2, 3],
    [3, 6],
  ])
})
