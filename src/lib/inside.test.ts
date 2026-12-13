import { expect, test } from 'bun:test'
import type { InspectLayer } from '../../shared/types'
import { decidedAt, draw, sample, visible } from './inside'

const top = [
  { id: 1, text: ' a', logit: 4, p: 0.5 },
  { id: 2, text: ' b', logit: 3, p: 0.2 },
  { id: 3, text: ' c', logit: 2, p: 0.1 },
  { id: 4, text: ' d', logit: 0, p: 0.01 },
]

test('temperature 1 keeps the ratios of the logits', () => {
  const c = sample(top, { temperature: 1, topK: 40, topP: 1 })
  expect(c[0]!.pTemp / c[1]!.pTemp).toBeCloseTo(Math.E, 5)
  expect(c.reduce((a, x) => a + x.pFinal, 0)).toBeCloseTo(1, 6)
})

test('low temperature concentrates, high flattens', () => {
  const cold = sample(top, { temperature: 0.1, topK: 40, topP: 1 })
  const hot = sample(top, { temperature: 5, topK: 40, topP: 1 })
  expect(cold[0]!.pTemp).toBeGreaterThan(0.99)
  expect(hot[0]!.pTemp).toBeLessThan(0.4)
})

test('top-k cuts by rank, top-p by cumulative mass', () => {
  const k = sample(top, { temperature: 1, topK: 2, topP: 1 })
  expect(k.map((c) => c.kept)).toEqual([true, true, false, false])
  expect(k[0]!.pFinal + k[1]!.pFinal).toBeCloseTo(1, 6)
  const p = sample(top, { temperature: 1, topK: 40, topP: 0.5 })
  expect(p.map((c) => c.kept)).toEqual([true, false, false, false])
  const p2 = sample(top, { temperature: 1, topK: 40, topP: 0.8 })
  expect(p2.filter((c) => c.kept).length).toBe(2)
})

test('draw walks the kept mass', () => {
  const c = sample(top, { temperature: 1, topK: 2, topP: 1 })
  expect(draw(c, 0)?.id).toBe(1)
  expect(draw(c, 0.99)?.id).toBe(2)
})

test('visible marks whitespace', () => {
  expect(visible(' hola\n')).toBe('·hola↵')
})

const layer = (search: number): InspectLayer => ({
  attn_mean: [],
  attn_heads_last: [],
  attn_norm: 0,
  mlp_norm: 0,
  resid_norm: 0,
  lens_top: [],
  lens_actions: { answer: 1 - search, search, execute: 0, abstain: 0 },
})

test('decidedAt: first layer that settles on the final action for good', () => {
  expect(decidedAt([0.2, 0.7, 0.3, 0.8, 0.9].map(layer), 'search')).toBe(3)
  expect(decidedAt([0.6, 0.7, 0.9].map(layer), 'search')).toBe(0)
  expect(decidedAt([0.1, 0.2].map(layer), 'search')).toBeNull()
})
