import { describe, expect, test } from 'bun:test'
import {
  buildRules,
  genNames,
  leakCheck,
  oracle,
  script,
  card,
  formula,
} from './rules.ts'
import type { Condition } from './rules.ts'
import { createRng } from './rng.ts'
import { runScriptTrusted } from './sandbox.ts'

const AVOID = ['Tiatraezae', 'Labs', 'Vatriaxor', 'Sunoxir']
const ds = await buildRules('test-seed', AVOID)

describe('reglas', () => {
  test('nombres: distintos, sin relación de substring, lejos de las entidades', () => {
    const names = genNames(createRng('n'), 60, AVOID)
    expect(new Set(names).size).toBe(60)
    for (const a of names) {
      expect(a.length).toBeGreaterThanOrEqual(5)
      for (const b of names) if (a !== b) expect(a.includes(b)).toBe(false)
      for (const w of AVOID) {
        expect(a.includes(w.toLowerCase())).toBe(false)
        expect(w.toLowerCase().includes(a)).toBe(false)
      }
    }
  })

  test('conjuntos disjuntos: nombres y tuplas de coeficientes', () => {
    const all = [...ds.sets.train, ...ds.sets.nuevas, ...ds.sets.forma_nueva]
    expect(new Set(all.map((r) => r.name)).size).toBe(all.length)
    for (const n of ds.sets.inexistentes)
      expect(all.some((r) => r.name === n)).toBe(false)
    const keys = all.map((r) => `${r.form}:${r.coefs.join(',')}`)
    expect(new Set(keys).size).toBe(all.length)
    expect(ds.sets.forma_nueva.every((r) => r.form === 'digitos')).toBe(true)
    expect(
      [...ds.sets.train, ...ds.sets.nuevas].some((r) => r.form === 'digitos'),
    ).toBe(false)
  })

  test('cada script de referencia coincide con el oráculo en el sandbox', async () => {
    for (const t of Object.values(ds.tests))
      for (const ex of t) {
        if (ex.target_action !== 'execute') continue
        const run = await runScriptTrusted(ex.target_text, null)
        const r = ex.rule!
        expect(run.ok && run.result).toBe(oracle(r.form!, r.coefs, r.a, r.b))
      }
  })

  test('la tarjeta lleva fórmula y un ejemplo correcto', () => {
    const d = ds.train[0]!
    const [a, b] = d.cardPair
    expect(d.node.content).toBe(card(d.spec, a, b))
    expect(d.node.content).toContain(formula(d.spec.form, d.spec.coefs))
    expect(d.node.content).toContain(
      `= ${oracle(d.spec.form, d.spec.coefs, a, b)}`,
    )
  })

  test('forma digitos: script y oráculo (suma de dígitos)', async () => {
    expect(oracle('digitos', [3], 12, 11)).toBe(1 + 3 + 5) // 135
    const run = await runScriptTrusted(script('digitos', [3], 12, 11), null)
    expect(run.ok && run.result).toBe(9)
  })

  test('condiciones: pesos = corpus, referencia = grafo + cadena', () => {
    expect(ds.cond.pesos.graph.length).toBe(0)
    expect(ds.cond.pesos.corpus.length).toBeGreaterThan(0)
    expect(ds.cond.referencia.corpus.length).toBe(0)
    expect(ds.cond.referencia.graph.length).toBe(ds.train.length)
    expect(
      ds.cond.pesos.train.every((e) => e.target_action === 'execute'),
    ).toBe(true)
    for (const e of ds.cond.referencia.train) {
      expect(e.target_action).toBe('search')
      expect(e.chain?.script).toBeTruthy()
      expect(e.target_text).toBe(e.rule!.name)
    }
  })

  test('sin fuga; y detecta una fuga plantada', () => {
    const texts = (extra: string[] = []) =>
      Object.fromEntries(
        (['pesos', 'referencia'] as Condition[]).map((c) => [
          c,
          [
            ...ds.cond[c].train.map((e) => JSON.stringify(e)),
            ...ds.cond[c].corpus,
            ...ds.cond[c].graph.map((n) => n.content),
            ...extra,
          ],
        ]),
      ) as Record<Condition, string[]>
    expect(() => leakCheck(ds, texts())).not.toThrow()
    expect(() =>
      leakCheck(ds, texts([`${ds.sets.nuevas[0]!.name} aparece`])),
    ).toThrow()
    expect(() =>
      leakCheck(ds, texts([`${ds.sets.inexistentes[0]!}`])),
    ).toThrow()
  })

  test('test inexistentes: abstenerse', () => {
    expect(
      ds.tests.inexistentes.every((e) => e.target_action === 'abstain'),
    ).toBe(true)
  })
})
