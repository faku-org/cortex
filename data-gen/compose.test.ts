import { describe, expect, test } from 'bun:test'
import { generateBiology } from './biology.ts'
import { buildComposeDataset } from './compose.ts'
import type { Example } from './types.ts'

const ops = [
  (a: string, b: string) => ({
    script: `return String(BigInt("${a}") + BigInt("${b}"));`,
    value: String(BigInt(a) + BigInt(b)),
  }),
  (a: string, b: string) => ({
    script: `return String(BigInt("${a}") - BigInt("${b}"));`,
    value: String(BigInt(a) - BigInt(b)),
  }),
  (a: string, b: string) => ({
    script: `return String(BigInt("${a}") * BigInt("${b}"));`,
    value: String(BigInt(a) * BigInt(b)),
  }),
]

function fixtureArithmetic(n: number): Example[] {
  const out: Example[] = []
  for (let i = 0; i < n; i++) {
    const a = i + 11
    const b = (i % 7) + 3
    const calc = ops[i % ops.length]!(String(a), String(b))
    out.push({
      id: `arith-test-${i}`,
      family: 'aritmetica',
      subtype: 'easy',
      split: 'test',
      prompt: `¿Cuánto es ${a} + ${b}?`,
      target_action: 'execute',
      target_text: calc.script,
      verify: {
        kind: 'script_result',
        expected: { value: calc.value, world: null },
      },
      entities: [],
    })
  }
  return out
}

const bioTest = generateBiology('cortex-h1-bio').test
const arithTest = fixtureArithmetic(120)

describe('compose dataset', () => {
  test('deterministic and fixed shape', () => {
    const a = buildComposeDataset(bioTest, arithTest, { seed: 's1' })
    const b = buildComposeDataset(bioTest, arithTest, { seed: 's1' })
    expect(JSON.stringify(a)).toBe(JSON.stringify(b))
    expect(a.questions.length).toBe(100)
    expect(a.questions.filter((q) => q.kind === 'independent').length).toBe(50)
    expect(a.questions.filter((q) => q.kind === 'dependent').length).toBe(50)
  })

  test('gold plan fields and module names are valid', () => {
    const data = buildComposeDataset(bioTest, arithTest, { seed: 's1' })
    const ids = new Set<string>()
    for (const q of data.questions) {
      expect(q.kind === 'independent' || q.kind === 'dependent').toBe(true)
      expect(q.gold_plan.length).toBe(2)
      for (const p of q.gold_plan) {
        expect(typeof p.id).toBe('string')
        expect(ids.has(p.id)).toBe(false)
        ids.add(p.id)
        expect(p.module === 'biology' || p.module === 'arithmetic').toBe(true)
        expect(typeof p.prompt).toBe('string')
        expect(p.prompt.length).toBeGreaterThan(0)
        expect(Array.isArray(p.depends_on)).toBe(true)
        expect(typeof p.gold_answer).toBe('string')
        expect(p.gold_answer.length).toBeGreaterThan(0)
      }
    }
  })

  test('independent parts are unrelated, dependent arithmetic consumes biology', () => {
    const data = buildComposeDataset(bioTest, arithTest, { seed: 's1' })
    for (const q of data.questions) {
      const [p1, p2] = q.gold_plan
      expect(p1!.module).toBe('biology')
      expect(p2!.module).toBe('arithmetic')
      if (q.kind === 'independent') {
        expect(p1!.depends_on).toEqual([])
        expect(p2!.depends_on).toEqual([])
        expect(p2!.prompt.includes('{dep}')).toBe(false)
      } else {
        expect(p1!.depends_on).toEqual([])
        expect(p2!.depends_on).toEqual([p1!.id])
        expect(p2!.prompt.includes('{dep}')).toBe(true)
        expect(/^-?\d+$/.test(p1!.gold_answer)).toBe(true)
        expect(/^-?\d+$/.test(p2!.gold_answer)).toBe(true)
      }
    }
  })

  test('dependent biology reuses the 25 numeric test items twice', () => {
    const data = buildComposeDataset(bioTest, arithTest, { seed: 's1' })
    const depBioIds = data.questions
      .filter((q) => q.kind === 'dependent')
      .map((q) => q.source_ids.biology)
    expect(new Set(depBioIds).size).toBe(25)
    const counts = new Map<string, number>()
    for (const id of depBioIds) counts.set(id, (counts.get(id) ?? 0) + 1)
    expect([...counts.values()].every((n) => n === 2)).toBe(true)
  })
})
