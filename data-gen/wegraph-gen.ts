/**
 * Familia `wegraph`: trazas verificables de WeGraph en Code Mode (`codemode.wegraph.*`).
 * Cada ejemplo arma un grafo sintético propio con palabras del pool de su split y un script de
 * referencia que se contrasta contra un oráculo independiente. Incluye lecturas (`graph.search`,
 * `graph.node`) y escrituras (`proposals.update` y `proposals.confirm`, que solo aplican con
 * confirmación explícita).
 */
import type { Pool } from './pools.ts'
import type { Rng } from './rng.ts'
import { runScriptTrusted } from './sandbox.ts'
import type { Example, FamilyOutput, GenCtx } from './types.ts'
import type { World } from './world.ts'
import type { WgState } from './wegraph.ts'

const fold = (s: string) =>
  s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase()

function buildState(rng: Rng, pool: Pool, n: number): WgState {
  const topics = rng.shuffle(pool.projects).slice(0, n)
  const tags = rng.shuffle(pool.keywords).slice(0, 2)
  const certainties = [0.9, 0.8, 0.7, 0.6, 0.5]
  const nodes = topics.map((topic, i) => ({
    id: `wg.${fold(topic)}`,
    type: 'Conocimiento',
    label: `Regla ${topic}`,
    content: `La regla ${topic} exige registrar ${tags[i % tags.length]} antes de publicar.`,
    org: 'eternum',
    tags: i % 2 === 0 ? [tags[0]!, tags[1]!] : [tags[0]!],
    certainty: certainties[i % certainties.length]!,
    version: 1,
    updated_at: `2026-01-0${i + 1}T00:00:00.000Z`,
    attrs: {},
  }))
  return {
    org: 'eternum',
    snapshot_version: 1,
    clock: 10,
    nodes,
    edges: [],
    candidates: [],
    audit: [],
  }
}

function worldOf(state: WgState): World {
  return {
    org: { id: 'org_0', name: 'Org', kind: 'personal', role: 'owner' },
    lists: [],
    items: [],
    wegraph: state,
  }
}

const tokens = (s: string) => fold(s).match(/[a-z0-9_]+/g) ?? []

interface Question {
  subtype: string
  prompt: string
  script: string
  value: unknown
  entities: string[]
}

function askTagIds(state: WgState, rng: Rng): Question {
  const nodes = state.nodes
  const tag = rng.pick(nodes[0]!.tags)
  const want = nodes
    .filter((n) => n.tags.some((t) => fold(t).includes(fold(tag))))
    .sort(
      (a, b) =>
        b.certainty - a.certainty ||
        b.updated_at.localeCompare(a.updated_at) ||
        a.id.localeCompare(b.id),
    )
    .map((n) => n.id)
  return {
    subtype: 'tag_ids',
    prompt: rng.pick([
      `En WeGraph, ¿qué nodos tienen el tag "${tag}"? Dame sus ids en el orden de graph.search.`,
      `Consultá WeGraph por el tag "${tag}" y devolvé los ids de las tarjetas.`,
      `¿Qué ids devuelve WeGraph al filtrar por tags: ["${tag}"]?`,
    ]),
    script: `const r = await codemode.wegraph.graph.search({ tags: ["${tag}"] });\nreturn r.cards.map((c) => c.id);`,
    value: want,
    entities: [tag],
  }
}

function askSearchCount(state: WgState, rng: Rng): Question {
  const node = rng.pick(state.nodes)
  const topic = node.label.replace(/^Regla /, '')
  const qt = tokens(topic)
  const count = state.nodes.filter((n) =>
    qt.some((t) => {
      const body = new Set([
        ...tokens(n.label),
        ...tokens(n.content),
        ...n.tags.flatMap((x) => tokens(x)),
      ])
      return body.has(t)
    }),
  ).length
  return {
    subtype: 'search_count',
    prompt: rng.pick([
      `En WeGraph, ¿cuántas tarjetas devuelve la búsqueda de "${topic}"?`,
      `Buscá "${topic}" en WeGraph y decime cuántas coincidencias hay.`,
      `¿Cuántos resultados tiene graph.search para la consulta "${topic}" en WeGraph?`,
    ]),
    script: `const r = await codemode.wegraph.graph.search({ query: "${topic}" });\nreturn r.returned;`,
    value: count,
    entities: [topic],
  }
}

function askNodeContent(state: WgState, rng: Rng): Question {
  const node = rng.pick(state.nodes)
  return {
    subtype: 'node_content',
    prompt: rng.pick([
      `En WeGraph, ¿qué contenido tiene el nodo "${node.id}"?`,
      `Traé el contenido del nodo "${node.id}" de WeGraph.`,
      `¿Qué dice el nodo "${node.id}" en WeGraph?`,
    ]),
    script: `const r = await codemode.wegraph.graph.node({ id: "${node.id}" });\nreturn r.node.content;`,
    value: node.content,
    entities: [node.id.replace(/^wg\./, '')],
  }
}

function askProposeAdd(state: WgState, rng: Rng): Question {
  const topic = rng.pick(
    rng.shuffle(state.nodes.map((n) => n.label.replace(/^Regla /, ''))),
  )
  const id = `wg.${fold(topic)}.nota`
  const content = `La nota ${topic} se guarda como propuesta auditada.`
  return {
    subtype: 'propose_add',
    prompt: rng.pick([
      `En WeGraph, proponé agregar el nodo "${id}" con label "Nota ${topic}" y contenido "${content}". Devolvé el estado del candidato.`,
      `Creá una propuesta en WeGraph para el nodo "${id}" (label "Nota ${topic}", contenido "${content}") y decime si quedó pendiente.`,
    ]),
    script: `const c = await codemode.wegraph.proposals.update({ rationale: "Hecho verificado", op: { op: "add_node", node: { id: "${id}", type: "Conocimiento", label: "Nota ${topic}", content: "${content}" } } });\nreturn c.status;`,
    value: 'pending',
    entities: [topic],
  }
}

function askConfirmWrite(state: WgState, rng: Rng): Question {
  const topic = rng.pick(state.nodes.map((n) => n.label.replace(/^Regla /, '')))
  const id = `wg.${fold(topic)}.hecho`
  const content = `El hecho ${topic} ya está confirmado en el grafo.`
  return {
    subtype: 'confirm_write',
    prompt: rng.pick([
      `En WeGraph, proponé y confirmá el nodo "${id}" (label "Hecho ${topic}", contenido "${content}"). Devolvé si se aceptó y cuántos nodos tiene el snapshot.`,
      `Agregá el nodo "${id}" en WeGraph con propuesta y confirmación explícita; informá accepted y node_count.`,
    ]),
    script: `const c = await codemode.wegraph.proposals.update({ rationale: "Hecho verificado", op: { op: "add_node", node: { id: "${id}", type: "Conocimiento", label: "Hecho ${topic}", content: "${content}" } } });\nconst d = await codemode.wegraph.proposals.confirm({ candidate_id: c.id, accepted: true });\nreturn { accepted: d.decision.accepted, node_count: d.snapshot.node_count };`,
    value: { accepted: true, node_count: state.nodes.length + 1 },
    entities: [topic],
  }
}

function ask(kind: string, state: WgState, rng: Rng): Question {
  if (kind === 'tag_ids') return askTagIds(state, rng)
  if (kind === 'search_count') return askSearchCount(state, rng)
  if (kind === 'node_content') return askNodeContent(state, rng)
  if (kind === 'propose_add') return askProposeAdd(state, rng)
  return askConfirmWrite(state, rng)
}

const KINDS = [
  'tag_ids',
  'search_count',
  'node_content',
  'propose_add',
  'confirm_write',
] as const

async function buildExample(
  rng: Rng,
  pool: Pool,
  ctx: GenCtx,
  kind: string,
): Promise<Example> {
  const state = buildState(rng, pool, rng.int(3, 4))
  const q = ask(kind, state, rng)
  const world = worldOf(structuredClone(state))
  const run = await runScriptTrusted(q.script, world)
  if (!run.ok || JSON.stringify(run.result) !== JSON.stringify(q.value)) {
    throw new Error(
      `script de referencia WeGraph no coincide con el oráculo (${kind}): ${JSON.stringify(run)} vs ${JSON.stringify(q.value)}`,
    )
  }
  return {
    id: '',
    family: 'wegraph',
    subtype: q.subtype,
    split: ctx.split,
    prompt: q.prompt,
    target_action: 'execute',
    target_text: q.script,
    verify: {
      kind: 'script_result',
      expected: { value: q.value, world: worldOf(state) },
    },
    entities: q.entities,
  }
}

export async function genWegraph(
  rng: Rng,
  pool: Pool,
  ctx: GenCtx,
): Promise<FamilyOutput> {
  const examples: Example[] = []
  for (let i = 0; i < ctx.count; i++) {
    examples.push(await buildExample(rng, pool, ctx, KINDS[i % KINDS.length]!))
  }
  return { examples }
}
