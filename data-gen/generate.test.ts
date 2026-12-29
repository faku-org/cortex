import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { generateDataset, pickSample } from './generate.ts'
import type { Dataset } from './generate.ts'
import { SPLITS } from './pools.ts'
import {
  ABSTAIN,
  ACTIONS,
  ACTION_TOKENS,
  ANSWER,
  EXECUTE,
  SEARCH,
  formatTarget,
} from './tokens.ts'
import type { Example } from './types.ts'
import { checkOps, parseOutput, verify } from './verify.ts'
import { CHECKLIST_OPS } from './world.ts'
import { WEGRAPH_OPS } from './wegraph.ts'

const COUNTS = { train: 24, val: 8, test: 8 }
const data: Dataset = await generateDataset({
  seed: 'test-seed',
  counts: COUNTS,
})
const all = (d: Dataset) => SPLITS.flatMap((s) => d.examples[s])

describe('determinismo', () => {
  test('misma seed -> mismo dataset', async () => {
    const again = await generateDataset({ seed: 'test-seed', counts: COUNTS })
    expect(JSON.stringify(again)).toBe(JSON.stringify(data))
  })
  test('otra seed -> otro dataset', async () => {
    const other = await generateDataset({ seed: 'otra', counts: COUNTS })
    expect(JSON.stringify(other.examples)).not.toBe(
      JSON.stringify(data.examples),
    )
  })
})

describe('estructura', () => {
  test('cada familia y split tiene ejemplos, ids únicos', () => {
    const ids = new Set(all(data).map((e) => e.id))
    expect(ids.size).toBe(all(data).length)
    for (const s of SPLITS) {
      for (const f of [
        'hechos',
        'aritmetica',
        'codemode',
        'wegraph',
        'imposibles',
      ]) {
        const n = data.examples[s].filter((e) => e.family === f).length
        expect(n).toBeGreaterThanOrEqual(Math.floor(COUNTS[s] * 0.9))
        expect(n).toBeLessThanOrEqual(COUNTS[s])
      }
    }
  })
  test('las cuatro acciones aparecen y cada una usa el tipo de verificación correcto', () => {
    const kindOf = {
      answer: 'answer_exact',
      search: 'search_query',
      execute: 'script_result',
      abstain: 'abstain',
    } as const
    for (const a of ACTIONS)
      expect(all(data).some((e) => e.target_action === a)).toBe(true)
    for (const e of all(data))
      expect(e.verify.kind).toBe(kindOf[e.target_action])
  })
  test('hechos: in_weights están en el corpus, held_out solo en el grafo', () => {
    for (const s of SPLITS) {
      const corpus = data.corpus[s].join('\n')
      const graphEntities = new Set(data.graph[s].map((n) => n.label))
      for (const e of data.examples[s].filter((x) => x.family === 'hechos')) {
        const ent = e.entities[0]!
        if (e.subtype === 'in_weights')
          expect(corpus).toContain(`${e.target_text}`)
        if (e.subtype === 'held_out') {
          expect(graphEntities.has(ent)).toBe(true)
          expect(
            corpus.includes(ent) &&
              corpus.includes(
                e.verify.kind === 'search_query' ? e.verify.expected.node : '',
              ),
          ).toBe(false)
        }
        if (e.subtype === 'unknown') {
          expect(graphEntities.has(ent)).toBe(false)
          expect(corpus.includes(ent)).toBe(false)
        }
      }
    }
  })
  test('tokens de acción distintos y formatTarget', () => {
    expect(new Set([ANSWER, SEARCH, EXECUTE, ABSTAIN]).size).toBe(4)
    expect(formatTarget('answer', '42')).toBe('<|answer|>42')
  })
  test('client.d.ts declara todas las ops permitidas', () => {
    const dts = readFileSync(new URL('./client.d.ts', import.meta.url), 'utf8')
    for (const op of CHECKLIST_OPS) {
      const [, res, verb] = op.split('.')
      expect(dts).toContain(`${res}: {`)
      expect(dts).toContain(`${verb}(`)
    }
    const wg = readFileSync(
      new URL('./wegraph-client.d.ts', import.meta.url),
      'utf8',
    )
    for (const op of WEGRAPH_OPS) {
      const [, res, verb] = op.split('.')
      expect(wg).toContain(`${res}: {`)
      expect(wg).toContain(`${verb}(`)
    }
  })
})

describe('sin fuga entre splits', () => {
  test('las palabras de entidades son disjuntas entre splits', () => {
    for (const a of SPLITS) {
      for (const b of SPLITS) {
        if (a >= b) continue
        const sb = new Set(data.entityWords[b])
        expect(data.entityWords[a].filter((w) => sb.has(w))).toEqual([])
      }
    }
  })
  test('ningún ejemplo menciona entidades de otro split', () => {
    for (const s of SPLITS) {
      const others = SPLITS.filter((o) => o !== s).flatMap(
        (o) => data.entityWords[o],
      )
      for (const e of data.examples[s]) {
        const text = JSON.stringify([
          e.prompt,
          e.target_text,
          e.verify,
          e.entities,
        ])
        for (const w of others) expect(text.includes(w)).toBe(false)
      }
    }
  })
  test('ningún prompt se repite entre splits', () => {
    const seenIn = new Map<string, string>()
    for (const s of SPLITS) {
      for (const e of data.examples[s]) {
        const prev = seenIn.get(e.prompt)
        expect(prev === undefined || prev === s).toBe(true)
        seenIn.set(e.prompt, s)
      }
    }
  })
})

describe('verificador', () => {
  test('acepta todos los targets', async () => {
    const bad: string[] = []
    for (const e of all(data)) {
      const r = await verify(e, formatTarget(e.target_action, e.target_text))
      if (!r.ok) bad.push(`${e.id}: ${r.reason}`)
    }
    expect(bad).toEqual([])
  }, 60000)

  const pick = (family: string, subtype?: string): Example =>
    all(data).find(
      (e) =>
        e.family === family && (subtype === undefined || e.subtype === subtype),
    )!

  test('rechaza acción equivocada', async () => {
    const e = pick('hechos', 'in_weights')
    expect((await verify(e, `${ABSTAIN}`)).ok).toBe(false)
    expect((await verify(e, `${SEARCH}${e.entities[0]}`)).ok).toBe(false)
    expect((await verify(e, e.target_text)).ok).toBe(false)
    expect((await verify(pick('imposibles'), `${ANSWER}42`)).ok).toBe(false)
  })
  test('aritmetica easy va a execute y el script da el valor', async () => {
    const e = pick('aritmetica', 'easy')
    expect(e.target_action).toBe('execute')
    expect((await verify(e, formatTarget('execute', e.target_text))).ok).toBe(
      true,
    )
    const v = (e.verify as { expected: { value: string } }).expected.value
    expect((await verify(e, `${ANSWER}${v}`)).ok).toBe(false)
  })
  test('rechaza respuesta equivocada y tolera formato en hechos', async () => {
    const e = pick('hechos', 'in_weights')
    expect((await verify(e, `${ANSWER}${e.target_text}1`)).ok).toBe(false)
    expect((await verify(e, `${ANSWER} ${e.target_text}.`)).ok).toBe(true)
  })
  test('search exige nombrar la entidad', async () => {
    const e = pick('hechos', 'held_out')
    expect((await verify(e, `${SEARCH}algo cualquiera`)).ok).toBe(false)
    expect(
      (await verify(e, `${SEARCH}${e.entities[0]!.toUpperCase()}`)).ok,
    ).toBe(true)
  })
  test('execute: valor equivocado, op fuera de client.d.ts, token prohibido, bucle', async () => {
    const e = pick('codemode', 'open_count')
    expect((await verify(e, `${EXECUTE}return 999999;`)).ok).toBe(false)
    expect(
      (
        await verify(
          e,
          `${EXECUTE}await codemode.checklist.items.create({listId:"x",text:"y"}); return 1;`,
        )
      ).reason,
    ).toContain('fuera de client.d.ts')
    expect((await verify(e, `${EXECUTE}return process.pid;`)).ok).toBe(false)
    const loop = await verify(e, `${EXECUTE}await 1; while (true) {}`)
    expect(loop.ok).toBe(false)
    expect(loop.reason).toContain('timeout')
  }, 20000)
  test('answer en vez de execute no pasa aunque el número coincida', async () => {
    const e = pick('aritmetica', 'hard')
    const v = (e.verify as { expected: { value: string } }).expected.value
    expect((await verify(e, `${ANSWER}${v}`)).ok).toBe(false)
  })
  test('parseOutput y checkOps', () => {
    expect(parseOutput('  <|execute|>return 1;<|endoftext|>')).toEqual({
      action: 'execute',
      text: 'return 1;',
    })
    expect(parseOutput('hola').action).toBeNull()
    expect(checkOps('await codemode.checklist.lists.list()')).toBeNull()
    expect(
      checkOps("await codemode.checklist.lists.delete({id:'a'})"),
    ).not.toBeNull()
  })
})

describe('muestra', () => {
  test('pickSample es determinística y estratificada', () => {
    const a = pickSample(data, 20)
    expect(a.map((e) => e.id)).toEqual(pickSample(data, 20).map((e) => e.id))
    expect(
      new Set(a.map((e) => `${e.family}/${e.subtype}`)).size,
    ).toBeGreaterThanOrEqual(10)
  })
  test('tokens por acción exportados', () => {
    expect(Object.keys(ACTION_TOKENS)).toEqual([...ACTIONS])
  })
})
