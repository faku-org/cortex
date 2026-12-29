import { describe, expect, test } from 'bun:test'
import { runScript } from './sandbox.ts'
import type { World } from './world.ts'
import { createWegraphHost } from './wegraph.ts'
import type { WgState } from './wegraph.ts'

function state(): WgState {
  return {
    org: 'eternum',
    snapshot_version: 1,
    clock: 0,
    nodes: [
      {
        id: 'cerro.base',
        type: 'Conocimiento',
        label: 'Cerro base',
        content: 'El cerro base tiene una regla.',
        org: 'eternum',
        tags: ['base'],
        certainty: 0.8,
        version: 1,
        updated_at: '2026-01-01T00:00:00.000Z',
        attrs: {},
      },
    ],
    edges: [],
    candidates: [],
    audit: [],
  }
}

const world = (s: WgState): World => ({
  org: { id: 'org_0', name: 'Org', kind: 'personal', role: 'owner' },
  lists: [],
  items: [],
  wegraph: s,
})

describe('escritura WeGraph: propose_update / confirm_update', () => {
  test('proponer no escribe el grafo; confirmar con accepted=true aplica y audita', async () => {
    const s = state()
    const host = createWegraphHost(s)
    const c = await host.proposals.update({
      rationale: 'Hecho verificado',
      proposed_by: 'cortex',
      op: {
        op: 'add_node',
        node: { id: 'cerro.nuevo', type: 'Conocimiento', label: 'Nuevo' },
      },
    })
    expect(c.status).toBe('pending')
    expect(c.decision).toBeNull()
    expect(s.nodes).toHaveLength(1)
    expect(s.snapshot_version).toBe(1)
    expect(s.audit.map((a) => a.action)).toEqual(['proposed'])

    const r = await host.proposals.confirm({
      candidate_id: c.id,
      accepted: true,
      note: 'ok',
    })
    expect(r.decision.accepted).toBe(true)
    expect(r.snapshot.version).toBe(2)
    expect(r.snapshot.node_count).toBe(2)
    expect(r.previous_snapshot_untouched).toBe(1)
    expect(s.nodes.map((n) => n.id)).toContain('cerro.nuevo')
    expect(s.candidates[0]!.status).toBe('accepted')
    expect(s.audit.map((a) => a.action)).toEqual(['proposed', 'accepted'])
    expect(s.audit.map((a) => a.seq)).toEqual([1, 2])
    expect(s.audit[1]!.snapshot_version).toBe(2)
  })

  test('rechazar deja el grafo intacto y audita el rechazo', async () => {
    const s = state()
    const host = createWegraphHost(s)
    const c = await host.proposals.update({
      rationale: 'dudoso',
      op: { op: 'remove_node', node_id: 'cerro.base' },
    })
    const r = await host.proposals.confirm({
      candidate_id: c.id,
      accepted: false,
      note: 'no va',
    })
    expect(r.decision.accepted).toBe(false)
    expect(s.nodes).toHaveLength(1)
    expect(s.snapshot_version).toBe(1)
    expect(s.candidates[0]!.status).toBe('rejected')
    expect(s.audit.map((a) => a.action)).toEqual(['proposed', 'rejected'])
  })

  test('una confirmación exige booleano y no se puede repetir', async () => {
    const s = state()
    const host = createWegraphHost(s)
    const c = await host.proposals.update({
      rationale: 'cambio',
      op: {
        op: 'revise_node',
        node_id: 'cerro.base',
        patch: { content: 'Otro contenido.' },
      },
    })
    await expect(
      host.proposals.confirm({ candidate_id: c.id, accepted: 'si' as never }),
    ).rejects.toThrow('booleano')
    await host.proposals.confirm({ candidate_id: c.id, accepted: true })
    expect(s.nodes[0]!.content).toBe('Otro contenido.')
    expect(s.nodes[0]!.version).toBe(2)
    await expect(
      host.proposals.confirm({ candidate_id: c.id, accepted: true }),
    ).rejects.toThrow('ya fue decidido')
    expect(s.audit).toHaveLength(2)
  })

  test('el runtime puede invocar las operaciones por tool (sandbox QuickJS)', async () => {
    const s = state()
    const w = world(s)
    const code =
      'const c = await codemode.wegraph.proposals.update({ rationale: "desde tool", op: { op: "add_node", node: { id: "cerro.tool", type: "Conocimiento", label: "Tool", content: "via execute" } } });\n' +
      'if (c.status !== "pending") return "mal";\n' +
      'const d = await codemode.wegraph.proposals.confirm({ candidate_id: c.id, accepted: true });\n' +
      'return { accepted: d.decision.accepted, version: d.snapshot.version };'
    const r = await runScript(code, w)
    expect(r.ok).toBe(true)
    if (r.ok) expect(r.result).toEqual({ accepted: true, version: 2 })
    expect(s.nodes.map((n) => n.id)).toContain('cerro.tool')
    expect(s.audit.map((a) => a.action)).toEqual(['proposed', 'accepted'])
  })

  test('el sandbox no deja confirmar sin accepted booleano', async () => {
    const s = state()
    const r = await runScript(
      'const c = await codemode.wegraph.proposals.update({ rationale: "x", op: { op: "remove_node", node_id: "cerro.base" } });\n' +
        'await codemode.wegraph.proposals.confirm({ candidate_id: c.id, accepted: "yes" });\nreturn 1;',
      world(s),
    )
    expect(r.ok).toBe(false)
    expect(s.nodes).toHaveLength(1)
  })
})
