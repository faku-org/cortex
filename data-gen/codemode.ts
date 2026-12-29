import type { Rng } from './rng.ts'
import type { Pool } from './pools.ts'
import { runScriptTrusted } from './sandbox.ts'
import type { Example, FamilyOutput, GenCtx } from './types.ts'
import type { ItemRec, ListRec, World } from './world.ts'

const TEMPLATES = [
  'Revisar el informe de {k}',
  'Llamar al proveedor de {k}',
  'Actualizar la documentación de {k}',
  'Preparar la demo de {k}',
  'Cerrar los pendientes de {k}',
]
const PLAIN = [
  'Ordenar la carpeta de tareas',
  'Pagar la factura del mes',
  'Agendar la reunión semanal',
  'Hacer backup de los archivos',
]

const hex = (rng: Rng, n: number) =>
  Array.from({ length: n }, () => rng.int(0, 15).toString(16)).join('')

export function buildWorld(rng: Rng, pool: Pool): World {
  const names = rng.shuffle(pool.projects).slice(0, rng.int(3, 5))
  const usedCodes = new Set<string>()
  const lists: ListRec[] = names.map((name) => {
    let code = name.slice(0, 2).toUpperCase()
    if (usedCodes.has(code)) code = name.slice(0, 3).toUpperCase()
    usedCodes.add(code)
    return { id: `ls_${hex(rng, 8)}`, name, code }
  })
  const items: ItemRec[] = []
  for (const l of lists) {
    const n = rng.int(4, 9)
    for (let number = 1; number <= n; number++) {
      const text = rng.chance(0.65)
        ? rng.pick(TEMPLATES).replace('{k}', rng.pick(pool.keywords))
        : rng.pick(PLAIN)
      const done = rng.chance(0.45)
      const day = String(rng.int(1, 28)).padStart(2, '0')
      items.push({
        id: `it_${hex(rng, 8)}`,
        number,
        shortId: `${l.code}-${number}`,
        listId: l.id,
        parentId: null,
        text,
        done,
        doneAt: done ? `2026-10-${day}T12:00:00.000Z` : null,
        resolution: done && rng.chance(0.5) ? 'Listo.' : null,
        createdAt: `2026-09-${day}T09:00:00.000Z`,
        updatedAt: `2026-10-${day}T09:00:00.000Z`,
        mentions: [],
      })
    }
  }
  return {
    org: {
      id: `org_${hex(rng, 6)}`,
      name: 'Equipo',
      kind: 'team',
      role: 'member',
    },
    lists,
    items,
  }
}

interface Question {
  subtype: string
  prompt: string
  script: string
  /** Oráculo: se calcula directo del mundo, sin pasar por el sandbox. */
  value: unknown
  entity: string[]
}

const LIST_LOOKUP = (name: string) =>
  `const lists = await codemode.checklist.lists.list();\nconst list = lists.find((l) => l.name === "${name}");\n`

function openCount(w: World, rng: Rng): Question {
  const l = rng.pick(w.lists)
  const open = w.items.filter((i) => i.listId === l.id && !i.done).length
  return {
    subtype: 'open_count',
    prompt: rng.pick([
      `¿Cuántos items sin completar tiene la lista "${l.name}"?`,
      `En mychecklist, ¿cuántos items abiertos hay en "${l.name}"?`,
      `¿Cuántos pendientes quedan en la lista "${l.name}"?`,
      `Decime cuántos items abiertos tiene "${l.name}".`,
    ]),
    script: `${LIST_LOOKUP(l.name)}return list ? list.open : null;`,
    value: open,
    entity: [l.name],
  }
}

function totalItems(w: World, rng: Rng): Question {
  return {
    subtype: 'total_items',
    prompt: rng.pick([
      '¿Cuántos items hay en total sumando todas mis listas?',
      'En mychecklist, ¿cuántos items vivos tengo entre todas las listas?',
      '¿Cuál es el total de items de todas mis listas?',
      'Sumá los items de todas las listas y decime el total.',
    ]),
    script: `const lists = await codemode.checklist.lists.list();\nreturn lists.reduce((sum, l) => sum + l.total, 0);`,
    value: w.items.length,
    entity: [],
  }
}

function doneInList(w: World, rng: Rng): Question {
  const l = rng.pick(w.lists)
  const done = w.items.filter((i) => i.listId === l.id && i.done).length
  return {
    subtype: 'done_in_list',
    prompt: rng.pick([
      `¿Cuántos items completados tiene la lista "${l.name}"?`,
      `En mychecklist, ¿cuántos items ya están hechos en "${l.name}"?`,
      `¿Cuántos items tildados hay en la lista "${l.name}"?`,
      `Decime cuántos items terminados tiene "${l.name}".`,
    ]),
    script: `${LIST_LOOKUP(l.name)}if (!list) return null;\nconst items = await codemode.checklist.items.list({ listId: list.id });\nreturn items.filter((i) => i.done).length;`,
    value: done,
    entity: [l.name],
  }
}

function searchIds(w: World, rng: Rng, pool: Pool): Question | null {
  const kws = rng
    .shuffle(pool.keywords)
    .filter((k) => w.items.some((i) => i.text.includes(k)))
  const kw = kws[0]
  if (!kw) return null
  const ids = w.items
    .filter((i) => i.text.toLowerCase().includes(kw.toLowerCase()))
    .map((i) => i.shortId)
    .sort()
  return {
    subtype: 'search_ids',
    prompt: rng.pick([
      `Listá los identificadores cortos de los items que mencionan "${kw}", ordenados.`,
      `¿Qué items de mychecklist hablan de "${kw}"? Dame sus identificadores cortos ordenados.`,
      `Buscá los items que mencionan "${kw}" y devolvé sus ids cortos ordenados.`,
      `Dame los identificadores cortos de todo item que hable de "${kw}", en orden.`,
    ]),
    script: `const hits = await codemode.checklist.items.search({ query: "${kw}" });\nreturn hits.map((h) => h.shortId).sort();`,
    value: ids,
    entity: [kw],
  }
}

function mostOpen(w: World, rng: Rng): Question | null {
  const counts = w.lists.map((l) => ({
    name: l.name,
    open: w.items.filter((i) => i.listId === l.id && !i.done).length,
  }))
  const max = Math.max(...counts.map((c) => c.open))
  const top = counts.filter((c) => c.open === max)
  if (top.length !== 1) return null
  return {
    subtype: 'most_open',
    prompt: rng.pick([
      '¿Qué lista tiene más items sin completar?',
      'En mychecklist, ¿cuál es la lista con más pendientes?',
      '¿Cuál es la lista que tiene más items abiertos?',
      'Dime qué lista acumula más tareas sin completar.',
    ]),
    script: `const lists = await codemode.checklist.lists.list();\nlet best = null;\nfor (const l of lists) if (best === null || l.open > best.open) best = l;\nreturn best ? best.name : null;`,
    value: top[0]!.name,
    entity: [],
  }
}

function firstOpenText(w: World, rng: Rng): Question | null {
  const l = rng.pick(w.lists)
  const first = w.items
    .filter((i) => i.listId === l.id && !i.done)
    .sort((a, b) => a.number - b.number)[0]
  if (!first) return null
  return {
    subtype: 'first_open_text',
    prompt: rng.pick([
      `¿Cuál es el texto del primer item sin completar de la lista "${l.name}"?`,
      `En "${l.name}", ¿qué dice el primer pendiente?`,
      `¿Qué texto tiene el primer item abierto de "${l.name}"?`,
      `Dame el texto del primer pendiente de la lista "${l.name}".`,
    ]),
    script: `${LIST_LOOKUP(l.name)}if (!list) return null;\nconst items = await codemode.checklist.items.list({ listId: list.id });\nconst first = items.find((i) => !i.done);\nreturn first ? first.text : null;`,
    value: first.text,
    entity: [l.name],
  }
}

const KINDS = [
  'open_count',
  'total_items',
  'done_in_list',
  'search_ids',
  'most_open',
  'first_open_text',
] as const

function ask(
  kind: (typeof KINDS)[number],
  w: World,
  rng: Rng,
  pool: Pool,
): Question | null {
  switch (kind) {
    case 'open_count':
      return openCount(w, rng)
    case 'total_items':
      return totalItems(w, rng)
    case 'done_in_list':
      return doneInList(w, rng)
    case 'search_ids':
      return searchIds(w, rng, pool)
    case 'most_open':
      return mostOpen(w, rng)
    case 'first_open_text':
      return firstOpenText(w, rng)
  }
}

export async function genCodemode(
  rng: Rng,
  pool: Pool,
  ctx: GenCtx,
): Promise<FamilyOutput> {
  const examples: Example[] = []
  for (let i = 0; i < ctx.count; i++) {
    const kind = KINDS[i % KINDS.length]!
    for (let attempt = 0; attempt < 60; attempt++) {
      const world = buildWorld(rng, pool)
      const q = ask(kind, world, rng, pool)
      if (!q) continue
      // Estas dos no nombran entidades: las listas entran al prompt para que sean propias del split.
      const named = kind === 'total_items' || kind === 'most_open'
      const prompt = named
        ? `${q.prompt} (listas: ${world.lists.map((l) => l.name).join(', ')})`
        : q.prompt
      // Mismo prompt con otro mundo es válido (otro dato, mismo script): no se deduplica adentro del split.
      const run = await runScriptTrusted(q.script, world)
      if (!run.ok || JSON.stringify(run.result) !== JSON.stringify(q.value)) {
        throw new Error(
          `script de referencia no coincide con el oráculo (${kind}): ${JSON.stringify(run)} vs ${JSON.stringify(q.value)}`,
        )
      }
      examples.push({
        id: '',
        family: 'codemode',
        subtype: q.subtype,
        split: ctx.split,
        prompt,
        target_action: 'execute',
        target_text: q.script,
        verify: { kind: 'script_result', expected: { value: q.value, world } },
        entities: named ? world.lists.map((l) => l.name) : q.entity,
      })
      break
    }
  }
  return { examples }
}
