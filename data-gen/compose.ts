// Two-part compose dataset for the oracle-plan dependency probe.
// Built from held-out test items: biology answers from out-bio/test.jsonl and
// arithmetic questions from out-v2/test.jsonl (arithmetica family only).
// Independent questions pair one biology item with one unrelated arithmetic item.
// Dependent questions pair a numeric biology item with arithmetic that consumes
// the previous answer through the {dep} placeholder.

import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { createRng } from './rng.ts'
import type { Example } from './types.ts'

export type ComposeModule = 'biology' | 'arithmetic'

export interface ComposePart {
  id: string
  module: ComposeModule
  prompt: string
  depends_on: string[]
  gold_answer: string
}

export interface ComposeQuestion {
  id: string
  kind: 'independent' | 'dependent'
  gold_plan: ComposePart[]
  source_ids: { biology: string; arithmetic: string }
}

export interface ComposeDataset {
  seed: string
  counts: { independent: number; dependent: number }
  sources: { biology: string; arithmetic: string }
  questions: ComposeQuestion[]
}

export interface ComposeOptions {
  seed?: string
  independentCount?: number
  dependentCount?: number
}

const NUM = /^-?\d+$/

export function goldPlanParts(question: ComposeQuestion): ComposePart[] {
  return question.gold_plan
}

function binary(script: string): { op: string; b: string } {
  const m = /BigInt\("(-?\d+)"\)\s*([+\-*])\s*BigInt\("(-?\d+)"\)/.exec(script)
  if (!m) throw new Error(`unsupported arithmetic script: ${script}`)
  return { op: m[2]!, b: m[3]! }
}

function dependentPrompt(rngKey: string, op: string, b: string): string {
  const rng = createRng(rngKey)
  if (op === '+') {
    return rng.pick([
      `¿Cuánto es {dep} + ${b}?`,
      `Sumá {dep} y ${b}.`,
      `Calculá {dep} + ${b}.`,
      `¿Qué da {dep} más ${b}?`,
    ])
  }
  if (op === '-') {
    return rng.pick([
      `¿Cuánto es {dep} - ${b}?`,
      `Restá ${b} a {dep}.`,
      `Calculá {dep} - ${b}.`,
      `¿Qué da {dep} menos ${b}?`,
    ])
  }
  if (op === '*') {
    return rng.pick([
      `¿Cuánto es {dep} × ${b}?`,
      `Multiplicá {dep} por ${b}.`,
      `Calculá {dep} × ${b}.`,
      `¿Qué da {dep} por ${b}?`,
    ])
  }
  throw new Error(`unsupported op: ${op}`)
}

function dependentGold(op: string, dep: string, b: string): string {
  const a = BigInt(dep)
  const bb = BigInt(b)
  if (op === '+') return String(a + bb)
  if (op === '-') return String(a - bb)
  if (op === '*') return String(a * bb)
  throw new Error(`unsupported op: ${op}`)
}

function arithmeticGold(ex: Example): string {
  if (ex.verify.kind !== 'script_result')
    throw new Error(`arithmetic example must be script_result: ${ex.id}`)
  return String(ex.verify.expected.value)
}

export function buildComposeDataset(
  bioTest: Example[],
  arithTest: Example[],
  opts: ComposeOptions = {},
): ComposeDataset {
  const seed = opts.seed ?? 'cortex-compose-v1'
  const independentCount = opts.independentCount ?? 50
  const dependentCount = opts.dependentCount ?? 50
  const arith = arithTest.filter((r) => r.family === 'aritmetica')
  const numericBio = bioTest.filter((r) => NUM.test(r.target_text))
  const nonNumericBio = bioTest.filter((r) => !NUM.test(r.target_text))

  const depBioBase = createRng(`${seed}/dep-bio`).shuffle(numericBio)
  if (depBioBase.length === 0)
    throw new Error('no numeric held-out biology test items')
  const depBioPool = createRng(`${seed}/dep-bio-repeat`).shuffle([
    ...depBioBase,
    ...depBioBase,
  ])
  const indBioPool = createRng(`${seed}/ind-bio`).shuffle(nonNumericBio)

  const easyArith = arith.filter((r) => r.subtype === 'easy')
  const depArithPool = createRng(`${seed}/dep-arith`)
    .shuffle(easyArith)
    .slice(0, dependentCount)
  if (depArithPool.length < dependentCount)
    throw new Error(
      `need ${dependentCount} easy arithmetic test items, got ${easyArith.length}`,
    )
  const reserved = new Set(depArithPool.map((r) => r.id))
  const indArithPool = createRng(`${seed}/ind-arith`)
    .shuffle(arith.filter((r) => !reserved.has(r.id)))
    .slice(0, independentCount)
  if (indBioPool.length < independentCount)
    throw new Error(
      `need ${independentCount} non-numeric biology test items, got ${nonNumericBio.length}`,
    )
  if (indArithPool.length < independentCount)
    throw new Error(
      `need ${independentCount} independent arithmetic test items, got ${indArithPool.length}`,
    )

  const questions: ComposeQuestion[] = []
  for (let i = 0; i < independentCount; i++) {
    const bio = indBioPool[i]!
    const ar = indArithPool[i]!
    const qid = `ind-${String(i + 1).padStart(3, '0')}`
    questions.push({
      id: qid,
      kind: 'independent',
      source_ids: { biology: bio.id, arithmetic: ar.id },
      gold_plan: [
        {
          id: `${qid}-p1`,
          module: 'biology',
          prompt: bio.prompt,
          depends_on: [],
          gold_answer: bio.target_text,
        },
        {
          id: `${qid}-p2`,
          module: 'arithmetic',
          prompt: ar.prompt,
          depends_on: [],
          gold_answer: arithmeticGold(ar),
        },
      ],
    })
  }

  for (let i = 0; i < dependentCount; i++) {
    const bio = depBioPool[i]!
    const ar = depArithPool[i]!
    const { op, b } = binary(ar.target_text)
    const qid = `dep-${String(i + 1).padStart(3, '0')}`
    const p1id = `${qid}-p1`
    questions.push({
      id: qid,
      kind: 'dependent',
      source_ids: { biology: bio.id, arithmetic: ar.id },
      gold_plan: [
        {
          id: p1id,
          module: 'biology',
          prompt: bio.prompt,
          depends_on: [],
          gold_answer: bio.target_text,
        },
        {
          id: `${qid}-p2`,
          module: 'arithmetic',
          prompt: dependentPrompt(`${seed}/dep-prompt/${ar.id}`, op, b),
          depends_on: [p1id],
          gold_answer: dependentGold(op, bio.target_text, b),
        },
      ],
    })
  }

  return {
    seed,
    counts: { independent: independentCount, dependent: dependentCount },
    sources: {
      biology: 'data-gen/out-bio/test.jsonl',
      arithmetic: 'data-gen/out-v2/test.jsonl',
    },
    questions,
  }
}

function parseJsonl(text: string): Example[] {
  return text
    .split('\n')
    .filter((l) => l.trim() !== '')
    .map((l) => JSON.parse(l) as Example)
}

export async function loadHeldOutTest(p: string): Promise<Example[]> {
  return parseJsonl(await readFile(p, 'utf8'))
}

export async function writeComposeDataset(
  data: ComposeDataset,
  outPath: string,
): Promise<void> {
  await mkdir(dirname(outPath), { recursive: true })
  await writeFile(outPath, JSON.stringify(data, null, 2) + '\n')
}

export async function runComposeCli(args: {
  seed?: string
  bioTestPath?: string
  arithTestPath?: string
  outPath?: string
  independentCount?: number
  dependentCount?: number
}): Promise<ComposeDataset> {
  const bioPath = args.bioTestPath ?? 'data-gen/out-bio/test.jsonl'
  const arPath = args.arithTestPath ?? 'data-gen/out-v2/test.jsonl'
  let bioTest: Example[]
  let arithTest: Example[]
  try {
    bioTest = await loadHeldOutTest(bioPath)
  } catch {
    throw new Error(`missing ${bioPath}; run bun run datagen:biology first`)
  }
  try {
    arithTest = await loadHeldOutTest(arPath)
  } catch {
    throw new Error(`missing ${arPath}; run bun run datagen first`)
  }
  const data = buildComposeDataset(bioTest, arithTest, {
    seed: args.seed,
    independentCount: args.independentCount,
    dependentCount: args.dependentCount,
  })
  const outPath = args.outPath ?? 'docs/hive-compose-results/dataset.json'
  await writeComposeDataset(data, outPath)
  return data
}

if (import.meta.main) {
  const arg = (name: string, fallback: string) => {
    const i = process.argv.indexOf(`--${name}`)
    return i >= 0 ? (process.argv[i + 1] ?? fallback) : fallback
  }
  const numArg = (name: string, fallback: number) => {
    const i = process.argv.indexOf(`--${name}`)
    return i >= 0 ? Number(process.argv[i + 1]) : fallback
  }
  const data = await runComposeCli({
    seed: arg('seed', 'cortex-compose-v1'),
    bioTestPath: arg('bio-test', 'data-gen/out-bio/test.jsonl'),
    arithTestPath: arg('arith-test', 'data-gen/out-v2/test.jsonl'),
    outPath: arg('out', 'docs/hive-compose-results/dataset.json'),
    independentCount: numArg('independent', 50),
    dependentCount: numArg('dependent', 50),
  })
  console.log(
    `compose dataset written: ${data.questions.length} questions ` +
      `(${data.counts.independent} independent, ${data.counts.dependent} dependent)`,
  )
}
