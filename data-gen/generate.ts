import { mkdir, writeFile } from 'node:fs/promises'
import { genArithmetic } from './arithmetic.ts'
import { genCodemode } from './codemode.ts'
import { genFacts } from './facts.ts'
import { genImpossible } from './impossible.ts'
import { genWegraph } from './wegraph-gen.ts'
import { buildPools, SPLITS } from './pools.ts'
import type { Split } from './pools.ts'
import { createRng } from './rng.ts'
import type { Example, GenCtx, GraphNode } from './types.ts'

export interface GenOptions {
  seed: string
  /** Ejemplos pedidos por familia en cada split. */
  counts: Record<Split, number>
}

export interface Dataset {
  seed: string
  examples: Record<Split, Example[]>
  /** Enunciados de los hechos `in_weights`: lo que el modelo tiene que haber visto al preentrenar. */
  corpus: Record<Split, string[]>
  /** Nodos de los hechos `held_out`: lo que vive solo en el grafo. */
  graph: Record<Split, GraphNode[]>
  /** Palabras base de las entidades de cada split (para auditar fuga). */
  entityWords: Record<Split, string[]>
}

export const DEFAULT_COUNTS: Record<Split, number> = {
  train: 250,
  val: 40,
  test: 40,
}

export async function generateDataset(opts: GenOptions): Promise<Dataset> {
  const { seed, counts } = opts
  const pools = buildPools(seed, counts)
  const seen = new Set<string>()
  const examples = {} as Dataset['examples']
  const corpus = {} as Dataset['corpus']
  const graph = {} as Dataset['graph']
  const entityWords = {} as Dataset['entityWords']

  for (const split of SPLITS) {
    const pool = pools[split]
    const root = createRng(`${seed}/${split}`)
    const ctx: GenCtx = { split, count: counts[split], seen }
    const facts = genFacts(root.fork('hechos'), pool, ctx)
    const arith = await genArithmetic(root.fork('aritmetica'), ctx)
    const code = await genCodemode(root.fork('codemode'), pool, ctx)
    const wg = await genWegraph(root.fork('wegraph'), pool, ctx)
    const imp = genImpossible(root.fork('imposibles'), pool, ctx)

    const counters = new Map<string, number>()
    const all = [
      ...facts.examples,
      ...arith.examples,
      ...code.examples,
      ...wg.examples,
      ...imp.examples,
    ]
    for (const ex of all) {
      const key = ex.family
      const n = counters.get(key) ?? 0
      counters.set(key, n + 1)
      ex.id = `${key}-${split}-${String(n).padStart(4, '0')}`
    }
    examples[split] = root.fork('order').shuffle(all)
    corpus[split] = facts.corpus ?? []
    graph[split] = facts.graph ?? []
    entityWords[split] = pool.words
  }
  return { seed, examples, corpus, graph, entityWords }
}

/** Muestra estratificada por (familia, subtipo), round-robin, determinística. */
export function pickSample(data: Dataset, n: number): Example[] {
  const rng = createRng(`${data.seed}/sample`)
  const buckets = new Map<string, Example[]>()
  for (const split of SPLITS) {
    for (const ex of data.examples[split]) {
      const key = `${ex.family}/${ex.subtype}`
      buckets.set(key, [...(buckets.get(key) ?? []), ex])
    }
  }
  const queues = [...buckets.keys()]
    .sort()
    .map((k) => rng.shuffle(buckets.get(k)!))
  const out: Example[] = []
  while (out.length < n && queues.some((q) => q.length > 0)) {
    for (const q of queues) {
      const ex = q.shift()
      if (ex && out.length < n) out.push(ex)
    }
  }
  return out
}

const jsonl = (rows: unknown[]) =>
  rows.map((r) => JSON.stringify(r)).join('\n') + '\n'

export async function writeDataset(
  data: Dataset,
  dir: string,
  sampleSize = 50,
): Promise<void> {
  await mkdir(dir, { recursive: true })
  for (const split of SPLITS)
    await writeFile(`${dir}/${split}.jsonl`, jsonl(data.examples[split]))
  await writeFile(
    `${dir}/corpus.jsonl`,
    jsonl(
      SPLITS.flatMap((s) => data.corpus[s].map((text) => ({ split: s, text }))),
    ),
  )
  await writeFile(
    `${dir}/graph.json`,
    JSON.stringify(
      {
        schema: 1,
        nodes: SPLITS.flatMap((s) =>
          data.graph[s].map((n) => ({ ...n, split: s })),
        ),
      },
      null,
      2,
    ),
  )
  await writeFile(`${dir}/sample.jsonl`, jsonl(pickSample(data, sampleSize)))
  await writeFile(`${dir}/stats.json`, JSON.stringify(stats(data), null, 2))
}

export function stats(data: Dataset) {
  const out: Record<string, Record<string, number>> = {}
  for (const split of SPLITS) {
    for (const ex of data.examples[split]) {
      for (const key of [
        `${ex.family}`,
        `${ex.family}/${ex.subtype}`,
        `action:${ex.target_action}`,
      ]) {
        out[key] ??= { train: 0, val: 0, test: 0 }
        out[key]![split]!++
      }
    }
  }
  return out
}

if (import.meta.main) {
  const arg = (name: string, fallback: string) => {
    const i = process.argv.indexOf(`--${name}`)
    return i >= 0 ? (process.argv[i + 1] ?? fallback) : fallback
  }
  const counts: Record<Split, number> = {
    train: Number(arg('train', String(DEFAULT_COUNTS.train))),
    val: Number(arg('val', String(DEFAULT_COUNTS.val))),
    test: Number(arg('test', String(DEFAULT_COUNTS.test))),
  }
  const data = await generateDataset({ seed: arg('seed', 'cortex-1'), counts })
  const out = arg(
    'out',
    new URL('./out', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
  )
  await writeDataset(data, out)
  console.log(`dataset escrito en ${out}`)
  console.table(stats(data))
}
