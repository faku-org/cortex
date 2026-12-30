import { mkdir, writeFile } from 'node:fs/promises'
import { createRng } from './rng.ts'
import type { Rng } from './rng.ts'
import type { Example } from './types.ts'
import { BIOLOGY_EXTRA_QUESTIONS } from './biology-extra.ts'
import { BIOLOGY_FACTS } from './biology-facts.ts'
import type { BiologyFact } from './biology-facts.ts'

export { BIOLOGY_FACTS } from './biology-facts.ts'
export type { BiologyFact } from './biology-facts.ts'

export interface BiologyDataset {
  seed: string
  train: Example[]
  val: Example[]
  test: Example[]
}

const SPLIT_COUNTS: Record<
  keyof Pick<BiologyDataset, 'train' | 'val' | 'test'>,
  number
> = { train: 2, val: 1, test: 1 }

export function generateBiology(seed = 'cortex-h1-bio'): BiologyDataset {
  const rng = createRng(seed)
  const out: BiologyDataset = { seed, train: [], val: [], test: [] }
  const seen = new Set<string>()
  const factIds = new Set(BIOLOGY_FACTS.map((f) => f.id))
  const extraKeys = Object.keys(BIOLOGY_EXTRA_QUESTIONS)
  if (
    extraKeys.length !== factIds.size ||
    extraKeys.some((id) => !factIds.has(id))
  ) {
    throw new Error('BIOLOGY_EXTRA_QUESTIONS keys must match BIOLOGY_FACTS')
  }
  const allPrompts = new Set<string>()
  for (const fact of BIOLOGY_FACTS) {
    if (new Set(fact.questions).size !== 4) {
      throw new Error(`duplicate question for ${fact.id}`)
    }
    for (const q of fact.questions) {
      if (allPrompts.has(q)) throw new Error(`prompt repeated: ${q}`)
      allPrompts.add(q)
    }
    const extra = BIOLOGY_EXTRA_QUESTIONS[fact.id]
    if (!extra || extra.length !== 2) {
      throw new Error(`fact ${fact.id} needs two extra questions`)
    }
    const local = new Set<string>()
    for (const q of extra) {
      if (!q || local.has(q) || allPrompts.has(q)) {
        throw new Error(`invalid extra question for ${fact.id}: ${q}`)
      }
      local.add(q)
      allPrompts.add(q)
    }
  }
  for (const fact of BIOLOGY_FACTS) {
    const qs = rng.fork(fact.id).shuffle(fact.questions)
    let cursor = 0
    for (const split of ['train', 'val', 'test'] as const) {
      for (let i = 0; i < SPLIT_COUNTS[split]; i++) {
        const prompt = qs[cursor++]!
        if (seen.has(prompt)) throw new Error(`prompt repeated: ${prompt}`)
        seen.add(prompt)
        out[split].push({
          id: `biologia-${split}-${fact.id}-${i}`,
          family: 'biologia',
          subtype: fact.category,
          split,
          prompt,
          target_action: 'answer',
          target_text: fact.answer,
          verify: { kind: 'answer_exact', expected: fact.answer },
          entities: [],
        })
      }
    }
  }
  for (const fact of BIOLOGY_FACTS) {
    for (const [i, prompt] of BIOLOGY_EXTRA_QUESTIONS[fact.id]!.entries()) {
      if (seen.has(prompt)) throw new Error(`prompt repeated: ${prompt}`)
      seen.add(prompt)
      out.train.push({
        id: `biologia-train-${fact.id}-extra-${i}`,
        family: 'biologia',
        subtype: fact.category,
        split: 'train',
        prompt,
        target_action: 'answer',
        target_text: fact.answer,
        verify: { kind: 'answer_exact', expected: fact.answer },
        entities: [],
      })
    }
  }
  return out
}

export function biologyStats(data: BiologyDataset) {
  const out: Record<string, Record<string, number>> = {}
  for (const split of ['train', 'val', 'test'] as const) {
    for (const ex of data[split]) {
      for (const key of ['biologia', `biologia/${ex.subtype}`]) {
        out[key] ??= { train: 0, val: 0, test: 0 }
        out[key][split] = (out[key][split] ?? 0) + 1
      }
    }
  }
  return out
}

const jsonl = (rows: unknown[]) =>
  rows.map((r) => JSON.stringify(r)).join('\n') + '\n'

export async function writeBiology(data: BiologyDataset, dir: string) {
  await mkdir(dir, { recursive: true })
  await writeFile(`${dir}/train.jsonl`, jsonl(data.train))
  await writeFile(`${dir}/val.jsonl`, jsonl(data.val))
  await writeFile(`${dir}/test.jsonl`, jsonl(data.test))
  await writeFile(
    `${dir}/stats.json`,
    JSON.stringify(biologyStats(data), null, 2) + '\n',
  )
}

export function biologyFactsFor(rng: Rng): BiologyFact[] {
  return rng.shuffle(BIOLOGY_FACTS)
}

if (import.meta.main) {
  const arg = (name: string, fallback: string) => {
    const i = process.argv.indexOf(`--${name}`)
    return i >= 0 ? (process.argv[i + 1] ?? fallback) : fallback
  }
  const seed = arg('seed', 'cortex-h1-bio')
  const data = generateBiology(seed)
  const out = arg(
    'out',
    new URL('./out-bio', import.meta.url).pathname.replace(
      /^\/([A-Za-z]:)/,
      '$1',
    ),
  )
  await writeBiology(data, out)
  console.log(`biology dataset written to ${out}`)
  console.table(biologyStats(data))
}
