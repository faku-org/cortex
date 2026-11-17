import { createRng } from './rng.ts'
import type { Rng } from './rng.ts'

export const SPLITS = ['train', 'val', 'test'] as const
export type Split = (typeof SPLITS)[number]

const ONSETS = [
  'b',
  'br',
  'd',
  'dr',
  'f',
  'g',
  'gr',
  'k',
  'kr',
  'l',
  'm',
  'n',
  'p',
  'pr',
  'r',
  's',
  't',
  'tr',
  'v',
  'z',
  'qu',
  'th',
  'x',
]
const VOWELS = ['a', 'e', 'i', 'o', 'u', 'a', 'e', 'o', 'ia', 'ae']
const CODAS = ['', '', '', 'n', 'r', 'l', 's', 'x', 'k', 'm']
const COMPANY_SUFFIXES = ['Labs', 'Systems', 'Works', 'Dynamics', 'Industries']

/** Generador de palabras ficticias únicas, ninguna substring de otra (para que `includes` sea fiable). */
function createWordGen(rng: Rng) {
  const used: string[] = []
  const make = (): string => {
    const syl = rng.int(2, 3)
    let w = ''
    for (let i = 0; i < syl; i++) {
      w +=
        rng.pick(ONSETS) +
        rng.pick(VOWELS) +
        (i === syl - 1 ? rng.pick(CODAS) : '')
    }
    return w.charAt(0).toUpperCase() + w.slice(1)
  }
  return {
    take(n: number): string[] {
      const out: string[] = []
      while (out.length < n) {
        const w = make()
        if (w.length < 5) continue
        const lw = w.toLowerCase()
        if (used.some((u) => u.includes(lw) || lw.includes(u))) continue
        used.push(lw)
        out.push(w)
      }
      return out
    },
  }
}

export interface Pool {
  persons: string[]
  cities: string[]
  companies: string[]
  /** Entidades que no existen ni en el corpus ni en el grafo: base de las abstenciones. */
  ghostPersons: string[]
  ghostCities: string[]
  ghostCompanies: string[]
  /** Nombres de listas de mychecklist. */
  projects: string[]
  /** Palabras clave que aparecen en el texto de los items. */
  keywords: string[]
  /** Todas las palabras base del split (para chequear fuga). */
  words: string[]
}

/** `counts[split]` = ejemplos por familia pedidos en ese split; dimensiona los pools. */
export function buildPools(
  seed: string,
  counts: Record<Split, number>,
): Record<Split, Pool> {
  const gen = createWordGen(createRng(`${seed}/words`))
  const pools = {} as Record<Split, Pool>
  for (const split of SPLITS) {
    const rng = createRng(`${seed}/${split}/pool`)
    const e = Math.ceil(counts[split] / 4) + 4
    const g = Math.ceil(counts[split] / 5) + 3
    const persons = gen.take(2 * e)
    const cities = gen.take(e)
    const companyWords = gen.take(e)
    const ghostPersonWords = gen.take(2 * g)
    const ghostCities = gen.take(g)
    const ghostCompanyWords = gen.take(g)
    const projects = gen.take(14)
    const keywords = gen.take(14)
    const words = [
      ...persons,
      ...cities,
      ...companyWords,
      ...ghostPersonWords,
      ...ghostCities,
      ...ghostCompanyWords,
      ...projects,
      ...keywords,
    ]
    const pairs = (w: string[]) =>
      Array.from(
        { length: w.length / 2 },
        (_, i) => `${w[2 * i]} ${w[2 * i + 1]}`,
      )
    const company = (w: string) => `${w} ${rng.pick(COMPANY_SUFFIXES)}`
    pools[split] = {
      persons: pairs(persons),
      cities,
      companies: companyWords.map(company),
      ghostPersons: pairs(ghostPersonWords),
      ghostCities,
      ghostCompanies: ghostCompanyWords.map(company),
      projects,
      keywords,
      words,
    }
  }
  return pools
}
