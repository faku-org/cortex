/**
 * Host local de WeGraph (subconjunto de su Code Mode) para trazas sintéticas y tests.
 * Grafo append-only en snapshots versionados: `proposals.update` solo encola un candidato;
 * nada cambia hasta `proposals.confirm` con `accepted: true` (confirmación explícita).
 * Cada propuesta y decisión queda en `audit`, y cada snapshot aplicado sube `snapshot_version`.
 */

export interface WgNode {
  id: string
  type: string
  label: string
  content: string
  org: string
  tags: string[]
  certainty: number
  version: number
  updated_at: string
  attrs: Record<string, unknown>
}

interface WgEdge {
  id: string
  from: string
  to: string
  relation: string
  weight: number
  note?: string
}

type WgOp =
  | {
      op: 'add_node'
      node: Partial<WgNode> & { id: string; type: string; label: string }
    }
  | {
      op: 'revise_node'
      node_id: string
      expected_version?: number
      patch: Partial<
        Pick<WgNode, 'label' | 'content' | 'certainty' | 'tags' | 'attrs'>
      >
    }
  | { op: 'remove_node'; node_id: string; expected_version?: number }
  | { op: 'add_edge'; edge: Omit<WgEdge, 'id'> & { id?: string } }
  | { op: 'remove_edge'; edge_id: string }

interface WgDecision {
  candidate_id: string
  accepted: boolean
  note: string | null
  decided_at: string
  snapshot_version: number
}

interface WgCandidate {
  id: string
  created_at: string
  proposed_by: string
  rationale: string
  base_version: number
  op: WgOp
  status: 'pending' | 'accepted' | 'rejected'
  decision: WgDecision | null
}

interface WgAuditEntry {
  seq: number
  at: string
  action: 'proposed' | 'accepted' | 'rejected'
  candidate_id: string
  rationale: string
  snapshot_version: number
}

export interface WgState {
  org: string
  snapshot_version: number
  clock: number
  nodes: WgNode[]
  edges: WgEdge[]
  candidates: WgCandidate[]
  audit: WgAuditEntry[]
}

export const WEGRAPH_OPS = [
  'wegraph.graph.search',
  'wegraph.graph.node',
  'wegraph.candidates.list',
  'wegraph.proposals.update',
  'wegraph.proposals.confirm',
] as const

export interface WgSearchArgs {
  query?: string
  tags?: string[]
  limit?: number
  min_certainty?: number
}

interface RankedNode {
  node: WgNode
  score: number
}

interface RankResult {
  query: string | null
  wanted: string[]
  qt: string[] | null
  scored: RankedNode[]
}

const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v))
const fold = (s: string) =>
  s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase()
const tokens = (s: string) => fold(s).match(/[a-z0-9_]+/g) ?? []
const snippet = (s: string, n = 160) => {
  const flat = s.replace(/\s+/g, ' ').trim()
  return flat.length <= n ? flat : `${flat.slice(0, n - 1).trimEnd()}…`
}

function tick(state: WgState): string {
  state.clock += 1
  return new Date(Date.UTC(2026, 0, 1) + state.clock * 1000).toISOString()
}

function tagMatches(wanted: string[], tags: string[]): boolean {
  const own = new Set(tags.flatMap((t) => [fold(t), ...tokens(t)]))
  return wanted.some((w) => own.has(w) || [...own].some((o) => o.includes(w)))
}

function scoreNode(node: WgNode, queryTokens: string[]): number {
  const label = new Set(tokens(node.label))
  const tags = new Set(node.tags.flatMap((t) => tokens(t)))
  const body = new Set(tokens(node.content))
  let score = 0
  for (const t of queryTokens) {
    if (label.has(t)) score += 3
    if (tags.has(t)) score += 2
    if (body.has(t)) score += 1
  }
  return score
}

function matchesSearch(
  node: WgNode,
  args: WgSearchArgs,
  wanted: string[],
): boolean {
  if (args.min_certainty !== undefined && node.certainty < args.min_certainty)
    return false
  return !wanted.length || tagMatches(wanted, node.tags)
}

function compareScored(a: RankedNode, b: RankedNode): number {
  return (
    b.score - a.score ||
    b.node.certainty - a.node.certainty ||
    b.node.updated_at.localeCompare(a.node.updated_at) ||
    a.node.id.localeCompare(b.node.id)
  )
}

function rankNodes(state: WgState, input: WgSearchArgs = {}): RankResult {
  const args = input ?? {}
  const query = args.query?.trim() || null
  const wanted = (args.tags ?? []).map((t) => fold(t.trim())).filter(Boolean)
  const qt = query ? tokens(query) : null
  const scored: RankedNode[] = []
  for (const node of state.nodes) {
    if (!matchesSearch(node, args, wanted)) continue
    const score = qt ? scoreNode(node, qt) : 0
    if (qt && score <= 0) continue
    scored.push({ node, score })
  }
  scored.sort(compareScored)
  return { query, wanted, qt, scored }
}

export function searchOracle(
  state: WgState,
  args: WgSearchArgs = {},
): WgNode[] {
  const limit = Math.min(args.limit ?? 20, 100)
  return rankNodes(state, args)
    .scored.slice(0, limit)
    .map((s) => s.node)
}

function addNodeOp(
  state: WgState,
  op: Extract<WgOp, { op: 'add_node' }>,
  now: string,
): void {
  if (state.nodes.some((n) => n.id === op.node.id))
    throw new Error(`ya existe el nodo ${op.node.id}`)
  const n = op.node
  state.nodes.push({
    id: n.id,
    type: n.type,
    label: n.label,
    content: n.content ?? '',
    org: n.org ?? state.org,
    tags: n.tags ?? [],
    certainty: n.certainty ?? 0.8,
    version: 1,
    updated_at: now,
    attrs: n.attrs ?? {},
  })
}

function assertVersion(expected: number | undefined, actual: number): void {
  if (expected !== undefined && expected !== actual)
    throw new Error(`versión esperada ${expected} != actual ${actual}`)
}

function reviseNodeOp(
  state: WgState,
  op: Extract<WgOp, { op: 'revise_node' }>,
  now: string,
): void {
  const node = state.nodes.find((n) => n.id === op.node_id)
  if (!node) throw new Error(`no existe el nodo ${op.node_id}`)
  assertVersion(op.expected_version, node.version)
  Object.assign(node, op.patch)
  node.version += 1
  node.updated_at = now
}

function removeNodeOp(
  state: WgState,
  op: Extract<WgOp, { op: 'remove_node' }>,
): void {
  const i = state.nodes.findIndex((n) => n.id === op.node_id)
  if (i < 0) throw new Error(`no existe el nodo ${op.node_id}`)
  assertVersion(op.expected_version, state.nodes[i]!.version)
  state.nodes.splice(i, 1)
  state.edges = state.edges.filter(
    (e) => e.from !== op.node_id && e.to !== op.node_id,
  )
}

function addEdgeOp(
  state: WgState,
  op: Extract<WgOp, { op: 'add_edge' }>,
): void {
  if (!state.nodes.some((n) => n.id === op.edge.from))
    throw new Error(`no existe el nodo ${op.edge.from}`)
  if (!state.nodes.some((n) => n.id === op.edge.to))
    throw new Error(`no existe el nodo ${op.edge.to}`)
  const id = op.edge.id ?? `${op.edge.from}->${op.edge.to}`
  if (state.edges.some((e) => e.id === id))
    throw new Error(`ya existe la arista ${id}`)
  state.edges.push({ ...op.edge, id })
}

function removeEdgeOp(
  state: WgState,
  op: Extract<WgOp, { op: 'remove_edge' }>,
): void {
  const i = state.edges.findIndex((e) => e.id === op.edge_id)
  if (i < 0) throw new Error(`no existe la arista ${op.edge_id}`)
  state.edges.splice(i, 1)
}

function applyOp(state: WgState, op: WgOp, now: string): void {
  switch (op.op) {
    case 'add_node':
      addNodeOp(state, op, now)
      return
    case 'revise_node':
      reviseNodeOp(state, op, now)
      return
    case 'remove_node':
      removeNodeOp(state, op)
      return
    case 'add_edge':
      addEdgeOp(state, op)
      return
    case 'remove_edge':
      removeEdgeOp(state, op)
      return
  }
  throw new Error('operación desconocida')
}

function edgeCount(state: WgState, id: string): number {
  return state.edges.filter((e) => e.from === id || e.to === id).length
}

function searchCard(state: WgState, node: WgNode, hasQuery: boolean) {
  return {
    id: node.id,
    type: node.type,
    label: node.label,
    scope: node.org,
    tags: clone(node.tags),
    certainty: node.certainty,
    version: node.version,
    updated_at: node.updated_at,
    edges: edgeCount(state, node.id),
    snippet: snippet(node.content),
    matched_on: hasQuery ? ['query', 'label'] : ['filter'],
  }
}

function searchGraph(state: WgState, input: WgSearchArgs = {}) {
  const { query, wanted, qt, scored } = rankNodes(state, input)
  const limit = Math.min(input?.limit ?? 20, 100)
  const cards = scored
    .slice(0, limit)
    .map(({ node }) => searchCard(state, node, qt !== null))
  return {
    snapshot_version: state.snapshot_version,
    query,
    matched: scored.length,
    returned: cards.length,
    truncated: scored.length > cards.length,
    filters: [
      ...(query ? [`query:${query}`] : []),
      ...(wanted.length ? [`tags:${wanted.join('|')}`] : []),
    ],
    cards,
  }
}

function nodeGraph(state: WgState, id: string) {
  const node = state.nodes.find((n) => n.id === id)
  if (!node) throw new Error(`NOT_FOUND: nodo ${id}`)
  const edges = state.edges.filter(
    (e) => e.from === node.id || e.to === node.id,
  )
  return {
    node: clone(node),
    archived: false,
    history: [{ version: node.version, updated_at: node.updated_at }],
    edges: clone(edges),
  }
}

function recordAudit(
  state: WgState,
  at: string,
  action: WgAuditEntry['action'],
  c: WgCandidate,
): void {
  state.audit.push({
    seq: state.audit.length + 1,
    at,
    action,
    candidate_id: c.id,
    rationale: c.rationale,
    snapshot_version: state.snapshot_version,
  })
}

interface ProposalInput {
  rationale: string
  op: WgOp
  proposed_by?: string
}

function proposeUpdate(state: WgState, input: ProposalInput) {
  if (typeof input?.rationale !== 'string' || !input.rationale.trim())
    throw new Error('rationale requerido')
  if (!input?.op || typeof input.op !== 'object')
    throw new Error('op requerido')
  const now = tick(state)
  const c: WgCandidate = {
    id: `cand-${state.candidates.length + 1}`,
    created_at: now,
    proposed_by: input.proposed_by ?? 'cortex',
    rationale: input.rationale.trim(),
    base_version: state.snapshot_version,
    op: clone(input.op),
    status: 'pending',
    decision: null,
  }
  state.candidates.push(c)
  recordAudit(state, now, 'proposed', c)
  return clone(c)
}

interface ConfirmInput {
  candidate_id: string
  accepted: boolean
  note?: string
  bump?: string
}

function confirmProposal(state: WgState, input: ConfirmInput) {
  if (typeof input?.accepted !== 'boolean')
    throw new Error('accepted debe ser booleano')
  const c = state.candidates.find((x) => x.id === input?.candidate_id)
  if (!c) throw new Error(`no existe el candidato ${input?.candidate_id}`)
  if (c.status !== 'pending')
    throw new Error(`el candidato ${c.id} ya fue decidido`)
  if (!input.accepted && input.bump !== undefined)
    throw new Error('un rechazo no lleva bump')
  const now = tick(state)
  const version = state.snapshot_version
  if (input.accepted) {
    applyOp(state, c.op, now)
    state.snapshot_version += 1
  }
  const decision: WgDecision = {
    candidate_id: c.id,
    accepted: input.accepted,
    note: input.note ?? null,
    decided_at: now,
    snapshot_version: state.snapshot_version,
  }
  c.status = input.accepted ? 'accepted' : 'rejected'
  c.decision = decision
  recordAudit(state, now, input.accepted ? 'accepted' : 'rejected', c)
  return {
    decision: clone(decision),
    snapshot: {
      version: state.snapshot_version,
      semver: `0.${state.snapshot_version}.0`,
      parent: version,
      created_at: now,
      reason: c.rationale,
      node_count: state.nodes.length,
      edge_count: state.edges.length,
      change: clone(c.op),
    },
    previous_snapshot_untouched: version,
  }
}

/** Host `codemode.wegraph` sobre `state` (mutable: refleja propuestas y confirmaciones). */
export function createWegraphHost(state: WgState) {
  return {
    graph: {
      search: async (input: WgSearchArgs) => searchGraph(state, input),
      node: async (input: { id: string }) => nodeGraph(state, input?.id),
    },
    candidates: {
      list: async () => clone(state.candidates),
    },
    proposals: {
      update: async (input: ProposalInput) => proposeUpdate(state, input),
      confirm: async (input: ConfirmInput) => confirmProposal(state, input),
    },
  }
}
