import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { createRng } from './rng.ts'
import { buildRules, leakCheck } from './rules.ts'
import type { Condition, RulesDataset, TestName } from './rules.ts'
import type { Example, GraphNode } from './types.ts'

/**
 * Genera los datos del experimento de referencias a partir del dataset principal (data-gen/out).
 * Salida en data-gen/out-rules/:
 *   pesos/ y referencia/  train.jsonl, val.jsonl, corpus.jsonl, graph.json (formato de `train/sft.py --data-dir`)
 *   test-{vistas,nuevas,forma_nueva,inexistentes}.jsonl, graph-eval.json, rules.json, stats.json (compartidos)
 */

const here = (p: string) =>
  new URL(p, import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')

const jsonl = (rows: unknown[]) =>
  rows.map((r) => JSON.stringify(r)).join('\n') + '\n'
const readJsonl = async <T>(path: string): Promise<T[]> =>
  (await readFile(path, 'utf8'))
    .split('\n')
    .filter((l) => l.trim())
    .map((l) => JSON.parse(l) as T)

interface MainGraph {
  schema: number
  nodes: (GraphNode & { split?: string })[]
}

export async function genRules(seed: string, mainDir: string, outDir: string) {
  const mTrain = await readJsonl<Example>(`${mainDir}/train.jsonl`)
  const mVal = await readJsonl<Example>(`${mainDir}/val.jsonl`)
  const mTest = await readJsonl<Example>(`${mainDir}/test.jsonl`)
  const mCorpus = await readJsonl<{ split: string; text: string }>(
    `${mainDir}/corpus.jsonl`,
  )
  const mGraph = JSON.parse(
    await readFile(`${mainDir}/graph.json`, 'utf8'),
  ) as MainGraph

  // Palabras que los nombres de reglas no pueden contener ni estar contenidas en.
  const avoid = new Set<string>()
  for (const ex of [...mTrain, ...mVal, ...mTest])
    for (const e of ex.entities) for (const w of e.split(/\s+/)) avoid.add(w)
  for (const n of mGraph.nodes)
    for (const w of n.label.split(/\s+/)) avoid.add(w)

  const ds = await buildRules(seed, [...avoid])

  await mkdir(outDir, { recursive: true })
  const trainTexts = {} as Record<Condition, string[]>
  for (const c of ['pesos', 'referencia'] as const) {
    const dir = `${outDir}/${c}`
    await mkdir(dir, { recursive: true })
    const order = createRng(`${seed}/reglas/orden/${c}`)
    const train = order.shuffle([...mTrain, ...ds.cond[c].train])
    const val = order.shuffle([...mVal, ...ds.cond[c].val])
    const corpus = [
      ...mCorpus,
      ...ds.cond[c].corpus.map((text) => ({ split: 'train', text })),
    ]
    const nodes = [
      ...mGraph.nodes,
      ...ds.cond[c].graph.map((n) => ({ ...n, split: 'train' })),
    ]
    await writeFile(`${dir}/train.jsonl`, jsonl(train))
    await writeFile(`${dir}/val.jsonl`, jsonl(val))
    await writeFile(`${dir}/corpus.jsonl`, jsonl(corpus))
    await writeFile(
      `${dir}/graph.json`,
      JSON.stringify({ schema: 1, nodes }, null, 2),
    )
    trainTexts[c] = [
      ...train.map((e) => JSON.stringify(e)),
      ...corpus.map((r) => r.text),
      ...nodes.map((n) => `${n.label} ${n.content}`),
    ]
  }
  // Fuga: ningún nombre de test ni tupla de coeficientes de test aparece en train (lanza si pasa).
  leakCheck(ds, trainTexts)

  const names: TestName[] = ['vistas', 'nuevas', 'forma_nueva', 'inexistentes']
  for (const t of names)
    await writeFile(`${outDir}/test-${t}.jsonl`, jsonl(ds.tests[t]))
  // Grafo de eval: todo el grafo principal + todas las tarjetas (train, nuevas, forma_nueva).
  await writeFile(
    `${outDir}/graph-eval.json`,
    JSON.stringify(
      {
        schema: 1,
        nodes: [
          ...mGraph.nodes,
          ...ds.allNodes.map((n) => ({ ...n, split: 'test' })),
        ],
      },
      null,
      2,
    ),
  )
  await writeFile(
    `${outDir}/rules.json`,
    JSON.stringify(
      {
        train: ds.sets.train,
        nuevas: ds.sets.nuevas,
        forma_nueva: ds.sets.forma_nueva,
        inexistentes: ds.sets.inexistentes,
      },
      null,
      2,
    ),
  )
  const stats = statsOf(ds, mTrain.length, mVal.length)
  await writeFile(`${outDir}/stats.json`, JSON.stringify(stats, null, 2))
  return { ds, stats }
}

export function statsOf(ds: RulesDataset, mainTrain: number, mainVal: number) {
  const s: Record<string, unknown> = {
    reglas: {
      train: ds.sets.train.length,
      nuevas: ds.sets.nuevas.length,
      forma_nueva: ds.sets.forma_nueva.length,
      inexistentes: ds.sets.inexistentes.length,
    },
    tests: Object.fromEntries(
      Object.entries(ds.tests).map(([k, v]) => [k, v.length]),
    ),
  }
  for (const c of ['pesos', 'referencia'] as const) {
    const x = ds.cond[c]
    s[c] = {
      train: mainTrain + x.train.length,
      val: mainVal + x.val.length,
      train_reglas: x.train.length,
      val_reglas: x.val.length,
      corpus_reglas: x.corpus.length,
      graph_reglas: x.graph.length,
    }
  }
  return s
}

if (import.meta.main) {
  const arg = (name: string, fallback: string) => {
    const i = process.argv.indexOf(`--${name}`)
    return i >= 0 ? (process.argv[i + 1] ?? fallback) : fallback
  }
  const out = arg('out', here('./out-rules'))
  const { stats } = await genRules(
    arg('seed', 'cortex-1'),
    arg('main', here('./out')),
    out,
  )
  console.log(`datos de reglas escritos en ${out}`)
  console.log(JSON.stringify(stats, null, 2))
}
