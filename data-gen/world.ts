/**
 * Mundo sintético de `mychecklist` y su host mock. Implementa el subconjunto de solo
 * lectura de `server/mcp/generated/client.d.ts` de mychecklist (ver `client.d.ts`).
 * Opcionalmente incluye un grafo WeGraph (`wegraph`) con sus operaciones de lectura y
 * escritura (`proposals.update` / `proposals.confirm`, ver `wegraph.ts`).
 */
import { createWegraphHost, WEGRAPH_OPS } from './wegraph.ts'
import type { WgState } from './wegraph.ts'
export interface ItemRec {
  id: string
  number: number
  shortId: string
  listId: string
  parentId: string | null
  text: string
  done: boolean
  doneAt: string | null
  resolution: string | null
  createdAt: string
  updatedAt: string
  mentions: never[]
}

export interface ListRec {
  id: string
  name: string
  code: string | null
}

export interface World {
  org: {
    id: string
    name: string
    kind: 'personal' | 'team'
    role: 'owner' | 'admin' | 'member'
  }
  lists: ListRec[]
  items: ItemRec[]
  /** Grafo WeGraph sintético (si está, el host expone `codemode.wegraph`). */
  wegraph?: WgState
}

export const EMPTY_WORLD: World = {
  org: { id: 'org_0', name: 'Org', kind: 'personal', role: 'owner' },
  lists: [],
  items: [],
}

/** Operaciones de mychecklist que el host mock implementa (y por lo tanto el verificador acepta). */
export const CHECKLIST_OPS = [
  'checklist.org.get',
  'checklist.lists.list',
  'checklist.lists.get',
  'checklist.items.list',
  'checklist.items.get',
  'checklist.items.search',
] as const

/** Operaciones de WeGraph (lectura + escritura con confirmación) que el host implementa. */
export const ALLOWED_OPS = [...CHECKLIST_OPS, ...WEGRAPH_OPS] as const

/**
 * Host `codemode`. IMPORTANTE: tiene que ser autocontenida (sin referencias a nada de
 * afuera): el sandbox la serializa con `toString()` y la evalúa adentro de un contexto vm.
 */
export function createHost(world: World) {
  const toList = (l: { id: string; name: string; code: string | null }) => {
    const its = world.items.filter((i) => i.listId === l.id)
    return {
      id: l.id,
      name: l.name,
      code: l.code,
      open: its.filter((i) => !i.done).length,
      total: its.length,
    }
  }
  const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v))
  const host = {
    checklist: {
      org: { get: async () => clone(world.org) },
      lists: {
        list: async () => world.lists.map(toList),
        get: async (input: { id: string }) => {
          const l = world.lists.find((x) => x.id === input.id)
          if (!l) throw new Error('NOT_FOUND: lista ' + input.id)
          return toList(l)
        },
      },
      items: {
        list: async (input: {
          listId: string
          limit?: number
          offset?: number
        }) => {
          const offset = input.offset ?? 0
          const limit = Math.min(input.limit ?? 500, 500)
          return clone(
            world.items
              .filter((i) => i.listId === input.listId)
              .sort((a, b) => a.number - b.number)
              .slice(offset, offset + limit),
          )
        },
        get: async (input: { id: string }) => {
          const it = world.items.find(
            (i) => i.id === input.id || i.shortId === input.id,
          )
          return it ? clone(it) : null
        },
        search: async (input: { query: string; first?: number }) => {
          const q = input.query.toLowerCase()
          const first = Math.min(input.first ?? 20, 50)
          const nameOf = (id: string) =>
            world.lists.find((l) => l.id === id)?.name ?? ''
          return world.items
            .filter((i) => i.text.toLowerCase().includes(q))
            .slice(0, first)
            .map((i) => ({
              id: i.id,
              shortId: i.shortId,
              listId: i.listId,
              listName: nameOf(i.listId),
              text: i.text,
              done: i.done,
            }))
        },
      },
    },
  }
  return world.wegraph
    ? { ...host, wegraph: createWegraphHost(world.wegraph) }
    : host
}
