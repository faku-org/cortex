import type { Rng } from './rng.ts'
import { runScriptTrusted } from './sandbox.ts'
import type { Example, FamilyOutput, GenCtx } from './types.ts'

interface Item {
  subtype: 'easy' | 'hard'
  prompt: string
  /** Respuesta calculada de forma independiente (oráculo). */
  value: string
  /** Solo `hard`: script de referencia que tiene que dar `value`. */
  script?: string
}

function easy(rng: Rng): Item {
  const kind = rng.int(0, 2)
  if (kind === 0) {
    const a = rng.int(10, 999)
    const b = rng.int(10, 999)
    return {
      subtype: 'easy',
      prompt: rng.pick([
        `¿Cuánto es ${a} + ${b}?`,
        `Sumá ${a} y ${b}.`,
        `Calculá ${a} + ${b}.`,
        `¿Qué da ${a} más ${b}?`,
      ]),
      value: String(a + b),
      script: `return String(BigInt("${a}") + BigInt("${b}"));`,
    }
  }
  if (kind === 1) {
    const a = rng.int(100, 999)
    const b = rng.int(10, a)
    return {
      subtype: 'easy',
      prompt: rng.pick([
        `¿Cuánto es ${a} - ${b}?`,
        `Restá ${b} a ${a}.`,
        `Calculá ${a} - ${b}.`,
        `¿Qué da ${a} menos ${b}?`,
      ]),
      value: String(a - b),
      script: `return String(BigInt("${a}") - BigInt("${b}"));`,
    }
  }
  const a = rng.int(2, 25)
  const b = rng.int(2, 9)
  return {
    subtype: 'easy',
    prompt: rng.pick([
      `¿Cuánto es ${a} × ${b}?`,
      `Multiplicá ${a} por ${b}.`,
      `Calculá ${a} × ${b}.`,
      `¿Qué da ${a} por ${b}?`,
    ]),
    value: String(a * b),
    script: `return String(BigInt("${a}") * BigInt("${b}"));`,
  }
}

function hard(rng: Rng): Item {
  const kind = rng.int(0, 3)
  if (kind === 0) {
    const a = rng.digits(rng.int(6, 9))
    const b = rng.digits(rng.int(6, 9))
    return {
      subtype: 'hard',
      prompt: rng.pick([
        `Calculá ${a} × ${b}.`,
        `¿Cuánto da ${a} por ${b}?`,
        `Multiplicá ${a} por ${b}.`,
      ]),
      value: String(BigInt(a) * BigInt(b)),
      script: `return String(BigInt("${a}") * BigInt("${b}"));`,
    }
  }
  if (kind === 1) {
    const a = rng.digits(rng.int(14, 18))
    const b = rng.digits(rng.int(14, 18))
    return {
      subtype: 'hard',
      prompt: rng.pick([
        `Calculá ${a} + ${b}.`,
        `¿Cuánto es ${a} más ${b}?`,
        `Sumá ${a} y ${b}.`,
      ]),
      value: String(BigInt(a) + BigInt(b)),
      script: `return String(BigInt("${a}") + BigInt("${b}"));`,
    }
  }
  if (kind === 2) {
    const n = rng.int(20, 30)
    let r = 1n
    for (let i = 2n; i <= BigInt(n); i++) r *= i
    return {
      subtype: 'hard',
      prompt: rng.pick([
        `¿Cuánto es ${n}! (factorial)?`,
        `Calculá el factorial de ${n}.`,
      ]),
      value: String(r),
      script: `let r = 1n;\nfor (let i = 2n; i <= ${n}n; i++) r *= i;\nreturn String(r);`,
    }
  }
  const b = rng.int(2, 99)
  const e = rng.int(50, 400)
  const m = rng.int(1000, 99999)
  let r = 1n
  for (let i = 0; i < e; i++) r = (r * BigInt(b)) % BigInt(m)
  return {
    subtype: 'hard',
    prompt: rng.pick([
      `Calculá ${b}^${e} mod ${m}.`,
      `¿Cuál es el resto de dividir ${b}^${e} por ${m}?`,
    ]),
    value: String(r),
    script: `let r = 1n;\nfor (let i = 0; i < ${e}; i++) r = (r * ${b}n) % ${m}n;\nreturn String(r);`,
  }
}

export async function genArithmetic(
  rng: Rng,
  ctx: GenCtx,
): Promise<FamilyOutput> {
  const examples: Example[] = []
  for (let i = 0; i < ctx.count; i++) {
    const isHard = i % 2 === 1
    let item: Item | null = null
    for (let attempt = 0; attempt < 100; attempt++) {
      const cand = isHard ? hard(rng) : easy(rng)
      if (!ctx.seen.has(cand.prompt)) {
        item = cand
        break
      }
    }
    if (!item) continue
    ctx.seen.add(item.prompt)
    if (item.script === undefined) {
      throw new Error(`sin script: ${item.prompt}`)
    }
    const run = await runScriptTrusted(item.script, null)
    if (!run.ok || run.result !== item.value) {
      throw new Error(
        `script de referencia no coincide con el oráculo: ${item.prompt} -> ${JSON.stringify(run)} vs ${item.value}`,
      )
    }
    examples.push({
      id: '',
      family: 'aritmetica',
      subtype: item.subtype,
      split: ctx.split,
      prompt: item.prompt,
      target_action: 'execute',
      target_text: item.script,
      verify: {
        kind: 'script_result',
        expected: { value: item.value, world: null },
      },
      entities: [],
    })
  }
  return { examples }
}
