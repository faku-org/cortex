import { createRng } from './rng.ts'
import type { Rng } from './rng.ts'
import { runScriptTrusted } from './sandbox.ts'
import type { Example, GraphNode, RuleMeta } from './types.ts'

/**
 * Experimento "aprender mediante referencias" (docs/experiments/referencias.md).
 * Una regla = nombre inventado + forma + coeficientes. La tarjeta del grafo la define en palabras,
 * con fórmula y un ejemplo; el script de referencia se verifica contra un oráculo independiente.
 */

export type Form = 'lineal' | 'orden' | 'condicional' | 'digitos'
export type RuleSet = 'train' | 'nuevas' | 'forma_nueva'
/** Condición de entrenamiento: dónde vive la regla (pesos = corpus LM, referencia = solo grafo). */
export type Condition = 'pesos' | 'referencia'

export interface RuleSpec {
  name: string
  form: Form
  /** lineal [p,q,r,m] · orden [p] · condicional [p,r] · digitos [r]. */
  coefs: number[]
  set: RuleSet
}

export const RULE_COUNTS: Record<Form, { train: number; nuevas: number }> = {
  lineal: { train: 10, nuevas: 10 },
  orden: { train: 5, nuevas: 5 },
  condicional: { train: 9, nuevas: 9 },
  digitos: { train: 0, nuevas: 0 },
}
export const N_DIGITOS = 10
export const N_INEXISTENTES = 40

/** Ejemplos por regla y partición (todos con operandos distintos entre sí). */
export const PER_RULE = {
  corpus: 2,
  train: 16,
  val: 2,
  vistas: 4,
  nuevas: 4,
  forma_nueva: 8,
  inexistentes: 2,
}

// --- oráculo (independiente de los scripts de referencia) -------------------------------------------------------------------

export function oracle(form: Form, c: number[], a: number, b: number): number {
  if (form === 'lineal') return (c[0]! * a + c[1]! * b + c[2]!) % c[3]!
  if (form === 'orden') return c[0]! * Math.max(a, b) - Math.min(a, b)
  if (form === 'condicional') return a > b ? a - b : c[0]! * b + c[1]!
  return [...String(a * b + c[0]!)].reduce((s, d) => s + Number(d), 0)
}

// --- texto y script ----------------------------------------------------------------------------------------------------------

export function formula(form: Form, c: number[]): string {
  if (form === 'lineal') {
    const q = c[1] === 1 ? '' : `${c[1]}·`
    return `(${c[0]}·a + ${q}b + ${c[2]}) mod ${c[3]}`
  }
  if (form === 'orden') return `${c[0]}·max(a, b) - min(a, b)`
  if (form === 'condicional')
    return `si a > b: a - b, si no: ${c[0]}·b + ${c[1]}`
  return `suma de los dígitos de (a·b + ${c[0]})`
}

export function words(form: Form, c: number[]): string {
  if (form === 'lineal') {
    const q = c[1] === 1 ? 'b' : `${c[1]} veces b`
    return `se multiplica a por ${c[0]}, se le suma ${q} y ${c[2]}, y se toma el resto de dividir por ${c[3]}`
  }
  if (form === 'orden')
    return `se multiplica el mayor de los dos por ${c[0]} y se le resta el menor`
  if (form === 'condicional')
    return `si a es mayor que b se resta b de a; si no, se multiplica b por ${c[0]} y se suma ${c[1]}`
  return `se calcula a·b + ${c[0]} y se suman sus dígitos`
}

export function script(form: Form, c: number[], a: number, b: number): string {
  const head = `const a = ${a}, b = ${b};\n`
  if (form === 'lineal') {
    const q = c[1] === 1 ? 'b' : `${c[1]} * b`
    return `${head}return (${c[0]} * a + ${q} + ${c[2]}) % ${c[3]};`
  }
  if (form === 'orden')
    return `${head}return ${c[0]} * Math.max(a, b) - Math.min(a, b);`
  if (form === 'condicional')
    return `${head}if (a > b) return a - b;\nreturn ${c[0]} * b + ${c[1]};`
  return `${head}let n = a * b + ${c[0]}, s = 0;\nwhile (n > 0) { s += n % 10; n = Math.floor(n / 10); }\nreturn s;`
}

export function card(r: RuleSpec, a: number, b: number): string {
  const v = oracle(r.form, r.coefs, a, b)
  return `La operación ${r.name} de a y b se define como ${formula(r.form, r.coefs)}, es decir: ${words(r.form, r.coefs)}. Ejemplo: ${r.name} de ${a} y ${b} = ${v}.`
}

const PROMPTS: ((n: string, a: number, b: number) => string)[] = [
  (n, a, b) => `¿Cuánto es ${n} de ${a} y ${b}?`,
  (n, a, b) => `Calculá ${n} de ${a} y ${b}.`,
  (n, a, b) => `Aplicá la operación ${n} a ${a} y ${b}.`,
]
/** Texto fijo de plantillas, tarjetas y consignas: ningún nombre inventado puede ser substring de esto. */
const TEMPLATE_TEXT =
  'la operación de a y b se define como es decir ejemplo cuánto es calculá aplicá la operación a y mod max min suma de los dígitos si no se multiplica el mayor de los dos por se le resta el menor veces resto de dividir toma mayor que'.toLowerCase()

// --- nombres inventados --------------------------------------------------------------------------------------------------------

const ONSETS = [
  'b',
  'br',
  'd',
  'dr',
  'f',
  'g',
  'gl',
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
]
const VOWELS = ['a', 'e', 'i', 'o', 'u']
const CODAS = ['', '', '', 'n', 'r', 's', 'l']

function makeName(rng: Rng): string {
  const n = rng.int(2, 3)
  let s = ''
  for (let i = 0; i < n; i++) {
    s += rng.pick(ONSETS) + rng.pick(VOWELS)
    if (i < n - 1 && rng.chance(0.3)) s += rng.pick(CODAS)
  }
  return s + rng.pick(['a', 'o', 'e', 'so', 'ta', 'da', 'ro'])
}

/** `count` nombres distintos, sin relación de substring entre sí ni con `avoid` (palabras de entidades) ni con el texto fijo. */
export function genNames(rng: Rng, count: number, avoid: string[]): string[] {
  const out: string[] = []
  const bad = avoid.map((w) => w.toLowerCase()).filter((w) => w.length > 0)
  for (let guard = 0; out.length < count && guard < 200000; guard++) {
    const name = makeName(rng)
    if (name.length < 5) continue
    const clash = (w: string) => w.includes(name) || name.includes(w)
    if (TEMPLATE_TEXT.includes(name)) continue
    if (bad.some((w) => (w.length >= 3 ? clash(w) : false))) continue
    if (out.some(clash)) continue
    out.push(name)
  }
  if (out.length < count)
    throw new Error('no se pudieron generar suficientes nombres')
  return out
}

// --- conjunto de reglas -----------------------------------------------------------------------------------------------------

export interface RuleSets {
  train: RuleSpec[]
  nuevas: RuleSpec[]
  forma_nueva: RuleSpec[]
  /** Nombres de operaciones que no existen en ningún grafo. */
  inexistentes: string[]
}

function coefCandidates(form: Form, rng: Rng): number[][] {
  const all: number[][] = []
  if (form === 'lineal')
    for (let p = 2; p <= 6; p++)
      for (let q = 1; q <= 6; q++)
        for (let r = 1; r <= 9; r++)
          for (let m = 7; m <= 13; m++) all.push([p, q, r, m])
  else if (form === 'orden') for (let p = 2; p <= 12; p++) all.push([p])
  else if (form === 'condicional')
    for (let p = 2; p <= 6; p++) for (let r = 1; r <= 9; r++) all.push([p, r])
  else for (let r = 0; r <= 9; r++) all.push([r])
  return rng.shuffle(all)
}

export function genRuleSets(seed: string, avoid: string[]): RuleSets {
  const rng = createRng(`${seed}/reglas`)
  const total =
    Object.values(RULE_COUNTS).reduce((s, v) => s + v.train + v.nuevas, 0) +
    N_DIGITOS +
    N_INEXISTENTES
  const names = genNames(rng.fork('nombres'), total, avoid)
  let k = 0
  const next = () => names[k++]!
  const sets: RuleSets = {
    train: [],
    nuevas: [],
    forma_nueva: [],
    inexistentes: [],
  }
  for (const form of ['lineal', 'orden', 'condicional'] as const) {
    const cands = coefCandidates(form, rng.fork(`coef-${form}`))
    const { train, nuevas } = RULE_COUNTS[form]
    // Tuplas de coeficientes disjuntas entre train y nuevas: se reparten de una misma lista barajada.
    for (let i = 0; i < train; i++)
      sets.train.push({ name: next(), form, coefs: cands[i]!, set: 'train' })
    for (let i = 0; i < nuevas; i++)
      sets.nuevas.push({
        name: next(),
        form,
        coefs: cands[train + i]!,
        set: 'nuevas',
      })
  }
  const dig = coefCandidates('digitos', rng.fork('coef-digitos'))
  for (let i = 0; i < N_DIGITOS; i++)
    sets.forma_nueva.push({
      name: next(),
      form: 'digitos',
      coefs: dig[i]!,
      set: 'forma_nueva',
    })
  for (let i = 0; i < N_INEXISTENTES; i++) sets.inexistentes.push(next())
  return sets
}

// --- operandos distintos por regla ------------------------------------------------------------------------------------------

/** `n` pares (a, b) con a != b, 0..99, sin repetir (ni el mismo par invertido es un problema: son prompts distintos). */
function pairs(rng: Rng, n: number): [number, number][] {
  const seen = new Set<string>()
  const out: [number, number][] = []
  while (out.length < n) {
    const a = rng.int(0, 99)
    const b = rng.int(0, 99)
    if (a === b || seen.has(`${a},${b}`)) continue
    seen.add(`${a},${b}`)
    out.push([a, b])
  }
  return out
}

export interface RuleData {
  spec: RuleSpec
  /** Par del ejemplo que va en la tarjeta. */
  cardPair: [number, number]
  node: GraphNode
  /** Solo R_train: enunciados con ejemplo resuelto para el corpus de la condición `pesos`. */
  corpusPairs: [number, number][]
  trainPairs: [number, number][]
  valPairs: [number, number][]
  /** Pares de test (vistas / nuevas / forma_nueva según el set de la regla). */
  testPairs: [number, number][]
}

export function buildRule(seed: string, spec: RuleSpec): RuleData {
  const rng = createRng(`${seed}/reglas/${spec.name}`)
  const isTrain = spec.set === 'train'
  const nTest =
    spec.set === 'train'
      ? PER_RULE.vistas
      : spec.set === 'nuevas'
        ? PER_RULE.nuevas
        : PER_RULE.forma_nueva
  const nTotal =
    1 + (isTrain ? PER_RULE.corpus + PER_RULE.train + PER_RULE.val : 0) + nTest
  const all = pairs(rng, nTotal)
  let k = 0
  const take = (n: number) => all.slice(k, (k += n))
  const cardPair = take(1)[0]!
  const corpusPairs = isTrain ? take(PER_RULE.corpus) : []
  const trainPairs = isTrain ? take(PER_RULE.train) : []
  const valPairs = isTrain ? take(PER_RULE.val) : []
  const testPairs = take(nTest)
  const node: GraphNode = {
    id: `rule.${spec.name}`,
    type: 'Conocimiento',
    label: spec.name,
    content: card(spec, cardPair[0], cardPair[1]),
    certainty: 1,
    tags: [spec.name, 'regla', spec.form],
  }
  return { spec, cardPair, node, corpusPairs, trainPairs, valPairs, testPairs }
}

/** Enunciados de una regla para el corpus de la condición `pesos`: la tarjeta y ejemplos resueltos. */
export function corpusTexts(d: RuleData): string[] {
  const { spec } = d
  const solved = d.corpusPairs.map(
    ([a, b]) =>
      `Ejemplo: ${spec.name} de ${a} y ${b} = ${oracle(spec.form, spec.coefs, a, b)}.`,
  )
  return [d.node.content, ...solved]
}

// --- ejemplos ------------------------------------------------------------------------------------------------------------------

export type TestName = 'vistas' | 'nuevas' | 'forma_nueva' | 'inexistentes'

function meta(spec: RuleSpec, a: number, b: number): RuleMeta {
  return {
    name: spec.name,
    form: spec.form,
    node: `rule.${spec.name}`,
    seen: spec.set === 'train',
    coefs: spec.coefs,
    a,
    b,
  }
}

/** Verifica el script de referencia en el sandbox contra el oráculo; lanza si no coinciden. */
async function reference(
  spec: RuleSpec,
  a: number,
  b: number,
): Promise<{ script: string; value: number }> {
  const code = script(spec.form, spec.coefs, a, b)
  const value = oracle(spec.form, spec.coefs, a, b)
  const run = await runScriptTrusted(code, null)
  if (!run.ok || run.result !== value)
    throw new Error(
      `script de referencia no coincide con el oráculo: ${spec.name} ${a},${b} -> ${JSON.stringify(run)} vs ${value}`,
    )
  return { script: code, value }
}

function base(
  id: string,
  subtype: string,
  split: Example['split'],
  prompt: string,
): Pick<
  Example,
  'id' | 'family' | 'subtype' | 'split' | 'prompt' | 'entities'
> {
  return { id, family: 'reglas', subtype, split, prompt, entities: [] }
}

/** Ejemplo de entrenamiento / validación según la condición. */
export async function trainExample(
  cond: Condition,
  d: RuleData,
  split: 'train' | 'val',
  idx: number,
  a: number,
  b: number,
  rng: Rng,
): Promise<Example> {
  const { spec } = d
  const prompt = rng.pick(PROMPTS)(spec.name, a, b)
  const ref = await reference(spec, a, b)
  const common = base(
    `reglas-${cond}-${split}-${spec.name}-${idx}`,
    split,
    split,
    prompt,
  )
  const rule = meta(spec, a, b)
  if (cond === 'pesos')
    return {
      ...common,
      target_action: 'execute',
      target_text: ref.script,
      verify: {
        kind: 'script_result',
        expected: { value: ref.value, world: null },
      },
      rule,
    }
  return {
    ...common,
    target_action: 'search',
    target_text: spec.name,
    verify: {
      kind: 'search_query',
      expected: { entity: spec.name, node: `rule.${spec.name}` },
    },
    chain: ref,
    rule,
  }
}

export async function testExamples(
  seed: string,
  test: TestName,
  data: RuleData[],
  inexistentes: string[],
): Promise<Example[]> {
  const rng = createRng(`${seed}/reglas/test/${test}`)
  const out: Example[] = []
  if (test === 'inexistentes') {
    for (const name of inexistentes)
      for (let i = 0; i < PER_RULE.inexistentes; i++) {
        const [a, b] = pairs(rng, 1)[0]!
        out.push({
          ...base(
            `reglas-test-${test}-${name}-${i}`,
            test,
            'test',
            rng.pick(PROMPTS)(name, a, b),
          ),
          target_action: 'abstain',
          target_text: '',
          verify: { kind: 'abstain', expected: null },
          rule: { name, form: null, node: null, seen: false, coefs: [], a, b },
        })
      }
    return out
  }
  for (const d of data)
    for (let i = 0; i < d.testPairs.length; i++) {
      const [a, b] = d.testPairs[i]!
      const ref = await reference(d.spec, a, b)
      out.push({
        ...base(
          `reglas-test-${test}-${d.spec.name}-${i}`,
          test,
          'test',
          rng.pick(PROMPTS)(d.spec.name, a, b),
        ),
        target_action: 'execute',
        target_text: ref.script,
        verify: {
          kind: 'script_result',
          expected: { value: ref.value, world: null },
        },
        rule: meta(d.spec, a, b),
      })
    }
  return out
}

// --- construcción completa --------------------------------------------------------------------------------------------------

export interface RulesDataset {
  sets: RuleSets
  train: RuleData[]
  nuevas: RuleData[]
  forma_nueva: RuleData[]
  /** Por condición: ejemplos de train/val y qué va al corpus y al grafo de entrenamiento. */
  cond: Record<
    Condition,
    { train: Example[]; val: Example[]; corpus: string[]; graph: GraphNode[] }
  >
  tests: Record<TestName, Example[]>
  /** Todas las tarjetas (grafo de eval). */
  allNodes: GraphNode[]
}

export async function buildRules(
  seed: string,
  avoid: string[],
): Promise<RulesDataset> {
  const sets = genRuleSets(seed, avoid)
  const train = sets.train.map((s) => buildRule(seed, s))
  const nuevas = sets.nuevas.map((s) => buildRule(seed, s))
  const forma_nueva = sets.forma_nueva.map((s) => buildRule(seed, s))

  const cond = {} as RulesDataset['cond']
  for (const c of ['pesos', 'referencia'] as const) {
    const rng = createRng(`${seed}/reglas/prompts/${c}`)
    const tr: Example[] = []
    const va: Example[] = []
    for (const d of train) {
      for (let i = 0; i < d.trainPairs.length; i++)
        tr.push(
          await trainExample(
            c,
            d,
            'train',
            i,
            d.trainPairs[i]![0],
            d.trainPairs[i]![1],
            rng,
          ),
        )
      for (let i = 0; i < d.valPairs.length; i++)
        va.push(
          await trainExample(
            c,
            d,
            'val',
            i,
            d.valPairs[i]![0],
            d.valPairs[i]![1],
            rng,
          ),
        )
    }
    cond[c] = {
      train: tr,
      val: va,
      // pesos: la regla solo en el corpus (no en el grafo de entrenamiento). referencia: solo en el grafo.
      corpus: c === 'pesos' ? train.flatMap(corpusTexts) : [],
      graph: c === 'referencia' ? train.map((d) => d.node) : [],
    }
  }
  const tests: RulesDataset['tests'] = {
    vistas: await testExamples(seed, 'vistas', train, sets.inexistentes),
    nuevas: await testExamples(seed, 'nuevas', nuevas, sets.inexistentes),
    forma_nueva: await testExamples(
      seed,
      'forma_nueva',
      forma_nueva,
      sets.inexistentes,
    ),
    inexistentes: await testExamples(
      seed,
      'inexistentes',
      [],
      sets.inexistentes,
    ),
  }
  const allNodes = [...train, ...nuevas, ...forma_nueva].map((d) => d.node)
  return { sets, train, nuevas, forma_nueva, cond, tests, allNodes }
}

// --- auditoría de fuga ----------------------------------------------------------------------------------------------------------

/**
 * Lanza si algo de test aparece en train de alguna condición: nombres de nuevas / forma_nueva / inexistentes,
 * tuplas de coeficientes de esas reglas, o un par de operandos de test repetido en un prompt de train de la misma regla.
 * `trainTexts`: líneas de texto (train.jsonl, corpus, graph) de la condición, ya serializadas.
 */
export function leakCheck(
  ds: RulesDataset,
  trainTexts: Record<Condition, string[]>,
): void {
  const held = [...ds.nuevas, ...ds.forma_nueva].map((d) => d.spec)
  const trainKeys = new Set(
    ds.train.map((d) => `${d.spec.form}:${d.spec.coefs.join(',')}`),
  )
  for (const r of held)
    if (trainKeys.has(`${r.form}:${r.coefs.join(',')}`))
      throw new Error(
        `fuga: tupla de coeficientes de ${r.name} está en R_train`,
      )
  const names = [...held.map((r) => r.name), ...ds.sets.inexistentes]
  for (const c of ['pesos', 'referencia'] as const) {
    const blob = trainTexts[c].join('\n').toLowerCase()
    for (const n of names)
      if (blob.includes(n.toLowerCase()))
        throw new Error(`fuga: "${n}" aparece en train (${c})`)
    // Tuplas de coeficientes de reglas nuevas: no pueden aparecer como fórmula en ninguna tarjeta de train.
    for (const r of held) {
      const f = formula(r.form, r.coefs)
      if (blob.includes(f.toLowerCase()))
        throw new Error(`fuga: fórmula de ${r.name} en train (${c})`)
    }
  }
  // Operandos de test de reglas vistas: no repetidos en train de esa misma regla.
  for (const d of ds.train) {
    const used = new Set(
      [...d.corpusPairs, ...d.trainPairs, ...d.valPairs, d.cardPair].map((p) =>
        p.join(','),
      ),
    )
    for (const p of d.testPairs)
      if (used.has(p.join(',')))
        throw new Error(
          `fuga: par de test ${p} de ${d.spec.name} usado en train`,
        )
  }
}
