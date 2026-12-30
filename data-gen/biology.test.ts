import { describe, expect, test } from 'bun:test'
import { BIOLOGY_FACTS, generateBiology, biologyStats } from './biology.ts'
import { BIOLOGY_EXTRA_QUESTIONS } from './biology-extra.ts'
import { createRng } from './rng.ts'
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

  test('extra paraphrases match fact ids and are unique', () => {
    const keys = Object.keys(BIOLOGY_EXTRA_QUESTIONS)
    expect(keys.length).toBe(BIOLOGY_FACTS.length)
    expect(new Set(keys)).toEqual(new Set(BIOLOGY_FACTS.map((f) => f.id)))
    const allOriginal = new Set(BIOLOGY_FACTS.flatMap((f) => [...f.questions]))
    const allExtra = new Set<string>()
    for (const fact of BIOLOGY_FACTS) {
      const extra = BIOLOGY_EXTRA_QUESTIONS[fact.id]
      expect(extra).toBeDefined()
      expect(extra!.length).toBe(2)
      expect(new Set(extra).size).toBe(2)
      for (const q of extra!) {
        expect(allOriginal.has(q)).toBe(false)
        expect(allExtra.has(q)).toBe(false)
        allExtra.add(q)
      }
    }
  })

  test('original train/val/test prompts and ids are preserved', () => {
    const rng = createRng('cortex-h1-bio')
    const byId = new Map(
      [...data.train, ...data.val, ...data.test].map((e) => [e.id, e]),
    )
    for (const fact of BIOLOGY_FACTS) {
      const qs = rng.fork(fact.id).shuffle(fact.questions)
      expect(byId.get(`biologia-train-${fact.id}-0`)?.prompt).toBe(qs[0])
      expect(byId.get(`biologia-train-${fact.id}-1`)?.prompt).toBe(qs[1])
      expect(byId.get(`biologia-val-${fact.id}-0`)?.prompt).toBe(qs[2])
      expect(byId.get(`biologia-test-${fact.id}-0`)?.prompt).toBe(qs[3])
    }
  })

  test('splits are disjoint and balanced per fact', () => {
    const all = [...data.train, ...data.val, ...data.test]
    expect(new Set(all.map((e) => e.prompt)).size).toBe(all.length)
    expect(new Set(all.map((e) => e.id)).size).toBe(all.length)
    expect(data.train.length).toBe(BIOLOGY_FACTS.length * 4)
    expect(data.val.length).toBe(BIOLOGY_FACTS.length)
    expect(data.test.length).toBe(BIOLOGY_FACTS.length)
    const stats = biologyStats(data)
    expect(stats.biologia).toEqual({
      train: BIOLOGY_FACTS.length * 4,
      val: BIOLOGY_FACTS.length,
      test: BIOLOGY_FACTS.length,
    })
  })

  test('extra questions are train-only with distinct ids', () => {
    const trainIds = new Set(data.train.map((e) => e.id))
    for (const fact of BIOLOGY_FACTS) {
      const extra = BIOLOGY_EXTRA_QUESTIONS[fact.id]!
      for (const [i, prompt] of extra.entries()) {
        const id = `biologia-train-${fact.id}-extra-${i}`
        expect(trainIds.has(id)).toBe(true)
        expect(data.val.some((e) => e.prompt === prompt)).toBe(false)
        expect(data.test.some((e) => e.prompt === prompt)).toBe(false)
      }
    }
    expect(data.train.length).toBe(
      BIOLOGY_FACTS.length * 2 + BIOLOGY_FACTS.length * 2,
    )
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
