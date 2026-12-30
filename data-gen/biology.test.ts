import { describe, expect, test } from 'bun:test'
import { BIOLOGY_FACTS, generateBiology, biologyStats } from './biology.ts'
import { formatTarget } from './tokens.ts'
import { verify } from './verify.ts'

const data = generateBiology('cortex-h1-bio')

describe('biology dataset', () => {
  test('deterministic generation', () => {
    expect(JSON.stringify(generateBiology('cortex-h1-bio'))).toBe(
      JSON.stringify(data),
    )
    expect(JSON.stringify(generateBiology('other-seed'))).not.toBe(
      JSON.stringify(data),
    )
  })

  test('facts have four unique paraphrases and short exact answers', () => {
    expect(BIOLOGY_FACTS.length).toBeGreaterThanOrEqual(80)
    expect(new Set(BIOLOGY_FACTS.map((f) => f.id)).size).toBe(
      BIOLOGY_FACTS.length,
    )
    for (const fact of BIOLOGY_FACTS) {
      expect(new Set(fact.questions).size).toBe(4)
      expect(fact.answer.length).toBeGreaterThan(0)
      expect(fact.answer.split(' ').length).toBe(1)
    }
  })

  test('splits are disjoint and balanced per fact', () => {
    const all = [...data.train, ...data.val, ...data.test]
    expect(new Set(all.map((e) => e.prompt)).size).toBe(all.length)
    expect(new Set(all.map((e) => e.id)).size).toBe(all.length)
    expect(data.train.length).toBe(BIOLOGY_FACTS.length * 2)
    expect(data.val.length).toBe(BIOLOGY_FACTS.length)
    expect(data.test.length).toBe(BIOLOGY_FACTS.length)
    const stats = biologyStats(data)
    expect(stats.biologia).toEqual({
      train: BIOLOGY_FACTS.length * 2,
      val: BIOLOGY_FACTS.length,
      test: BIOLOGY_FACTS.length,
    })
  })

  test('every example is answer_exact and verifier accepts its target', async () => {
    for (const ex of [...data.train, ...data.val, ...data.test]) {
      expect(ex.target_action).toBe('answer')
      expect(ex.verify.kind).toBe('answer_exact')
      const r = await verify(ex, formatTarget(ex.target_action, ex.target_text))
      expect(r.ok).toBe(true)
    }
  })
})
