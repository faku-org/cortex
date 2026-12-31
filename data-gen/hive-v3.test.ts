import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { verify } from './verify.ts'
import { formatTarget } from './tokens.ts'
import type { Example } from './types.ts'

const freeze = JSON.parse(
  readFileSync(new URL('./hive-v3/freeze.json', import.meta.url), 'utf8'),
)

function readJsonl(rel: string): Example[] {
  return readFileSync(new URL(rel, import.meta.url), 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line) as Example)
}

describe('hive v3 frozen dataset', () => {
  test('sizes match the freeze manifest', () => {
    expect(freeze.math.n_concepts).toBe(105)
    expect(freeze.biology.n_concepts).toBe(253)
    expect(readJsonl('./hive-v3/math-theory/test.jsonl').length).toBe(210)
    expect(readJsonl('./hive-v3/biology/test.jsonl').length).toBe(506)
  })

  test('aliases are accepted and old exact match still works', async () => {
    const row = readJsonl('./hive-v3/biology/train.jsonl').find(
      (ex) => ex.verify.kind === 'answer_exact' && ex.verify.aliases?.length,
    )
    expect(row).toBeDefined()
    const alias =
      row!.verify.kind === 'answer_exact' ? row!.verify.aliases![0]! : ''
    const ok = await verify(row!, formatTarget('answer', alias))
    expect(ok.ok).toBe(true)
    const bad = await verify(row!, formatTarget('answer', 'zzzz'))
    expect(bad.ok).toBe(false)
  })
})
