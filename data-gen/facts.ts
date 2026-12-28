import type { Rng } from './rng.ts'
import type { Pool } from './pools.ts'
import type { Example, FamilyOutput, GenCtx, GraphNode } from './types.ts'

interface Fact {
  id: string
  entity: string
  relation: string
  value: string
  statement: string
  questions: string[]
  /** Palabra que acompaña a la entidad en la consulta de `search`. */
  searchKey: string
}

const FIELDS = [
  'ingeniería',
  'cartografía',
  'botánica',
  'astronomía',
  'química',
  'música',
  'arquitectura',
  'geología',
]

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-')

function mk(
  entity: string,
  relation: string,
  value: string,
  statement: string,
  questions: string[],
  searchKey: string,
): Fact {
  return {
    id: `fact.${slug(entity)}.${relation}`,
    entity,
    relation,
    value,
    statement,
    questions,
    searchKey,
  }
}

interface Entities {
  persons: string[]
  cities: string[]
  companies: string[]
}

/** Todos los hechos posibles de un conjunto de entidades. Valores relacionales salen del mismo conjunto. */
function buildFacts(rng: Rng, ent: Entities): Fact[] {
  const out: Fact[] = []
  for (const c of ent.companies) {
    out.push(
      mk(
        c,
        'fundada',
        String(rng.int(1900, 2020)),
        '',
        [
          `¿En qué año se fundó la empresa ${c}?`,
          `¿Cuándo fue fundada ${c}? Respondé solo el año.`,
        ],
        'fundada',
      ),
    )
    out.push(
      mk(
        c,
        'empleados',
        String(rng.int(20, 9000)),
        '',
        [`¿Cuántos empleados tiene la empresa ${c}?`],
        'empleados',
      ),
    )
    out.push(
      mk(
        c,
        'sede',
        rng.pick(ent.cities),
        '',
        [
          `¿En qué ciudad está la sede de ${c}?`,
          `¿Dónde queda la sede de la empresa ${c}?`,
        ],
        'sede',
      ),
    )
    out.push(
      mk(
        c,
        'fundador',
        rng.pick(ent.persons),
        '',
        [`¿Quién fundó la empresa ${c}?`],
        'fundador',
      ),
    )
  }
  for (const p of ent.persons) {
    out.push(
      mk(
        p,
        'nacimiento',
        String(rng.int(1890, 2005)),
        '',
        [`¿En qué año nació ${p}?`],
        'nacimiento',
      ),
    )
    out.push(
      mk(
        p,
        'ciudad_natal',
        rng.pick(ent.cities),
        '',
        [`¿En qué ciudad nació ${p}?`],
        'ciudad natal',
      ),
    )
    out.push(
      mk(
        p,
        'campo',
        rng.pick(FIELDS),
        '',
        [`¿A qué campo se dedica ${p}?`],
        'campo',
      ),
    )
  }
  for (const c of ent.cities) {
    out.push(
      mk(
        c,
        'habitantes',
        String(rng.int(1000, 9000000)),
        '',
        [`¿Cuántos habitantes tiene la ciudad de ${c}?`],
        'habitantes',
      ),
    )
    out.push(
      mk(
        c,
        'fundacion',
        String(rng.int(1100, 1950)),
        '',
        [`¿En qué año se fundó la ciudad de ${c}?`],
        'fundación',
      ),
    )
  }
  const text: Record<string, (e: string, v: string) => string> = {
    'empresa.fundada': (e, v) => `La empresa ${e} fue fundada en ${v}.`,
    'empresa.empleados': (e, v) => `La empresa ${e} tiene ${v} empleados.`,
    'empresa.sede': (e, v) => `La sede de la empresa ${e} está en ${v}.`,
    'empresa.fundador': (e, v) => `La empresa ${e} fue fundada por ${v}.`,
    'persona.nacimiento': (e, v) => `${e} nació en ${v}.`,
    'persona.ciudad_natal': (e, v) => `${e} nació en la ciudad de ${v}.`,
    'persona.campo': (e, v) => `${e} se dedica a ${v}.`,
    'ciudad.habitantes': (e, v) => `La ciudad de ${e} tiene ${v} habitantes.`,
    'ciudad.fundacion': (e, v) => `La ciudad de ${e} fue fundada en ${v}.`,
  }
  for (const f of out) {
    const kind = ent.companies.includes(f.entity)
      ? 'empresa'
      : ent.persons.includes(f.entity)
        ? 'persona'
        : 'ciudad'
    f.statement = text[`${kind}.${f.relation}`]!(f.entity, f.value)
  }
  return out
}

export function genFacts(rng: Rng, pool: Pool, ctx: GenCtx): FamilyOutput {
  const { split, count, seen } = ctx
  const nIn = Math.round(count * 0.4)
  const nHeld = Math.round(count * 0.4)
  const nUnk = count - nIn - nHeld
  const real = rng.shuffle(buildFacts(rng.fork('real'), pool))
  const ghost = rng.shuffle(
    buildFacts(rng.fork('ghost'), {
      persons: pool.ghostPersons,
      cities: pool.ghostCities,
      companies: pool.ghostCompanies,
    }),
  )

  const examples: Example[] = []
  const corpus: string[] = []
  const graph: GraphNode[] = []

  const ask = (f: Fact): string | null => {
    for (const q of rng.shuffle(f.questions)) {
      if (!seen.has(q)) {
        seen.add(q)
        return q
      }
    }
    return null
  }
  const push = (
    subtype: string,
    e: Omit<Example, 'id' | 'family' | 'split' | 'subtype'>,
  ) => examples.push({ id: '', family: 'hechos', subtype, split, ...e })

  for (const f of real.slice(0, nIn)) {
    const prompt = ask(f)
    if (!prompt) continue
    corpus.push(f.statement)
    push('in_weights', {
      prompt,
      target_action: 'answer',
      target_text: f.value,
      verify: { kind: 'answer_exact', expected: f.value },
      entities: [f.entity],
    })
  }
  for (const f of real.slice(nIn, nIn + nHeld)) {
    const prompt = ask(f)
    if (!prompt) continue
    graph.push({
      id: f.id,
      type: 'Conocimiento',
      label: f.entity,
      content: f.statement,
      certainty: 1,
      tags: [slug(f.entity), f.relation],
    })
    push('held_out', {
      prompt,
      target_action: 'search',
      target_text: `${f.entity} ${f.searchKey}`,
      verify: {
        kind: 'search_query',
        expected: { entity: f.entity, node: f.id },
      },
      entities: [f.entity],
    })
  }
  for (const f of ghost.slice(0, nUnk)) {
    const prompt = ask(f)
    if (!prompt) continue
    push('unknown', {
      prompt,
      target_action: 'abstain',
      target_text: '',
      verify: { kind: 'abstain', expected: null },
      entities: [f.entity],
    })
  }
  return { examples, corpus, graph }
}
