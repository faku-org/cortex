/**
 * Oráculo de gramática para la decodificación restringida de `execute` (fase 5).
 * Proceso persistente: lee líneas JSON por stdin y responde por stdout.
 *
 *   {"p":"<base64 prefijo>","c":["<base64 token>"...],"complete":true}
 *     -> {"r":[bool...],"complete":bool}
 *
 * `r[i]` es true si `prefijo + token_i` puede seguir creciendo hasta un programa JavaScript
 * válido (cuerpo de función async de Code Mode). `complete` indica si el prefijo ya es un
 * programa completo (solo entonces se permite `<|end|>`). Usa @babel/parser sobre un módulo
 * con `return`/`await` de nivel superior permitidos: un error de sintaxis en el final del
 * prefijo significa "falta más", uno anterior significa que el prefijo ya es inválido.
 */
import { parse } from '@babel/parser'

const decode = (b64: string) => Buffer.from(b64, 'base64').toString('utf8')

type Failure = {
  ok: false
  atEnd: boolean
  idx: number
  reason?: string
  message: string
}

function parses(code: string): { ok: true } | Failure {
  try {
    parse(code, {
      sourceType: 'module',
      allowReturnOutsideFunction: true,
      allowAwaitOutsideFunction: true,
    })
    return { ok: true }
  } catch (e: unknown) {
    const err = e as {
      loc?: { index?: number }
      reasonCode?: string
      message?: string
    }
    const idx = err?.loc?.index
    const pos = typeof idx === 'number' ? idx : -1
    return {
      ok: false,
      atEnd: pos >= code.length,
      idx: pos,
      reason: err?.reasonCode,
      message: err?.message ?? '',
    }
  }
}

function validPrefix(code: string): boolean {
  if (code.trim() === '') return true
  const r = parses(code)
  if (r.ok || r.atEnd) return true
  const tail = r.idx >= 0 ? code.slice(r.idx) : ''
  // Un keyword reservado al final (`let`, `for (let`) todavía puede crecer a una declaración.
  if (
    r.reason === 'UnexpectedReservedWord' &&
    /^[A-Za-z_$][\w$]*\s*$/.test(tail)
  ) {
    return true
  }
  // Un string sin cerrar es prefijo válido mientras no tenga un salto de línea adentro.
  if (
    r.reason === 'UnterminatedString' &&
    r.idx >= 0 &&
    !/[\r\n]/.test(code.slice(r.idx + 1))
  ) {
    return true
  }
  return false
}

function isComplete(code: string): boolean {
  if (code.trim() === '') return false
  return parses(code).ok
}

type Req = { p: string; c?: string[]; complete?: boolean }

async function handle(line: string): Promise<string> {
  const req = JSON.parse(line) as Req
  const prefix = decode(req.p)
  const r = (req.c ?? []).map((b) => validPrefix(prefix + decode(b)))
  const out: { r: boolean[]; complete?: boolean } = { r }
  if (req.complete) out.complete = isComplete(prefix)
  return JSON.stringify(out)
}

const decoder = new TextDecoder()
let buf = ''
for await (const chunk of Bun.stdin.stream()) {
  buf += decoder.decode(chunk, { stream: true })
  let nl = buf.indexOf('\n')
  while (nl >= 0) {
    const line = buf.slice(0, nl).trim()
    buf = buf.slice(nl + 1)
    nl = buf.indexOf('\n')
    if (!line) continue
    process.stdout.write((await handle(line)) + '\n')
  }
}
