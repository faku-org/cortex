// Subconjunto de solo lectura de `server/mcp/generated/client.d.ts` de mychecklist
// (E:/Proyectos/faku-org/mychecklist), generado allá por `wcm gen`. Copiado a mano: las
// interfaces y las firmas son las mismas; se omiten las operaciones de escritura.
// El host mock de `world.ts` implementa exactamente estas operaciones (`ALLOWED_OPS`).

interface List {
  id: string
  name: string
  /** Código corto de la lista: el medio del identificador de sus items (`AA` en `AA-12`). */
  code: string | null
  /** Items sin completar. */
  open: number
  /** Items vivos. */
  total: number
}

interface Mention {
  id: string
  shortId: string | null
  listId: string
  listName: string
  title: string
  done: boolean
}

interface Item {
  id: string
  number: number | null
  shortId: string | null
  listId: string
  parentId: string | null
  /** Markdown. */
  text: string
  done: boolean
  doneAt: string | null
  resolution: string | null
  createdAt: string
  updatedAt: string
  mentions: Mention[]
}

interface SearchHit {
  id: string
  shortId: string | null
  listId: string
  listName: string
  text: string
  done: boolean
}

interface Org {
  id: string
  name: string
  kind: 'personal' | 'team'
  role: 'owner' | 'admin' | 'member'
}

declare const codemode: {
  checklist: {
    org: {
      get(): Promise<Org>
    }
    lists: {
      list(): Promise<List[]>
      get(input: { id: string }): Promise<List>
    }
    items: {
      /** Items vivos de una lista, planos y en orden. Hasta 500 por llamada; seguí con `offset`. */
      list(input: {
        listId: string
        limit?: number
        offset?: number
      }): Promise<Item[]>
      /** Un item vivo por id o por identificador corto (`AA-12`), o null si no existe. */
      get(input: { id: string }): Promise<Item | null>
      /** Busca items por texto en toda la organización (hasta 50). */
      search(input: { query: string; first?: number }): Promise<SearchHit[]>
    }
  }
}
