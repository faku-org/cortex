import { runScript } from './sandbox.ts'
import { ACTION_TOKENS, ACTIONS } from './tokens.ts'
import type { Action } from './tokens.ts'
import type { Example } from './types.ts'
import { ALLOWED_OPS } from './world.ts'

export interface VerifyResult {
  ok: boolean
  reason: string
  /** Acción que emitió el modelo (null si no empieza con un token de acción). */
  action: Action | null
}

/** Separa la salida cruda del modelo en (acción, texto). El texto va después del token. */
export function parseOutput(output: string): {
  action: Action | null
  text: string
} {
  const out = output.replace(/<\|endoftext\|>\s*$/, '').trimStart()
  for (const a of ACTIONS) {
    const tok = ACTION_TOKENS[a]
    if (out.startsWith(tok))
      return { action: a, text: out.slice(tok.length).trim() }
  }
  return { action: null, text: out.trim() }
}

const norm = (s: string) =>
  s
    .normalize('NFD')
    .replace(/\p{M}/gu, '')
    .toLowerCase()
    .trim()
    .replace(/[.\s]+$/, '')
    .replace(/\s+/g, ' ')

/** Rechaza llamadas a operaciones que no están en `client.d.ts` (subconjunto implementado). */
export function checkOps(script: string): string | null {
  for (const m of script.matchAll(/\bcodemode((?:\s*\.\s*[A-Za-z_]\w*)+)/g)) {
    const path = m[1]!
      .split('.')
      .map((p) => p.trim())
      .filter(Boolean)
      .slice(0, 3)
      .join('.')
    if (!ALLOWED_OPS.some((op) => op === path || op.startsWith(`${path}.`)))
      return `operación fuera de client.d.ts: codemode.${path}`
  }
  return null
}

type Target = Pick<Example, 'verify' | 'target_action'>

export async function verify(
  ex: Target,
  output: string,
): Promise<VerifyResult> {
  const { action, text } = parseOutput(output)
  if (action === null)
    return { ok: false, reason: 'sin token de acción', action }
  if (action !== ex.target_action)
    return {
      ok: false,
      reason: `acción ${action}, se esperaba ${ex.target_action}`,
      action,
    }
  const v = ex.verify
  switch (v.kind) {
    case 'abstain':
      return { ok: true, reason: 'abstención', action }
    case 'answer_exact': {
      const accepted = [v.expected, ...(v.aliases ?? [])]
      return accepted.some((ans) => norm(text) === norm(ans))
        ? { ok: true, reason: 'respuesta exacta', action }
        : {
            ok: false,
            reason: `respuesta "${text}", se esperaba "${v.expected}"`,
            action,
          }
    }
    case 'search_query':
      return text !== '' && norm(text).includes(norm(v.expected.entity))
        ? { ok: true, reason: 'la consulta nombra la entidad', action }
        : {
            ok: false,
            reason: `la consulta no nombra a "${v.expected.entity}"`,
            action,
          }
    case 'script_result': {
      if (text === '') return { ok: false, reason: 'script vacío', action }
      const bad = checkOps(text)
      if (bad) return { ok: false, reason: bad, action }
      const run = await runScript(
        text,
        v.expected.world ? structuredClone(v.expected.world) : null,
      )
      if (!run.ok)
        return { ok: false, reason: `el script falló: ${run.error}`, action }
      return JSON.stringify(run.result) === JSON.stringify(v.expected.value)
        ? { ok: true, reason: 'el script da el valor esperado', action }
        : {
            ok: false,
            reason: `resultado ${JSON.stringify(run.result)}, se esperaba ${JSON.stringify(v.expected.value)}`,
            action,
          }
    }
  }
}
