/**
 * Puente CLI para el runtime en Python (fase 5). Lee un JSON por stdin y escribe un JSON por stdout.
 *
 *   {"mode":"validate","code":"..."}              -> {"ok":bool,"error"?:string}
 *   {"mode":"run","code":"...","world":{...}|null} -> {"ok":bool,"result"?:..,"error"?:string}
 *
 * `validate` NO ejecuta: compila el script como cuerpo de función async (parsea) y solo admite
 * `codemode.<ruta>` que esté en `client.d.ts` (`ALLOWED_OPS`) y sin tokens prohibidos del sandbox.
 * `run` valida y después ejecuta con el mismo sandbox que `verify.ts` (Worker + vm, deadline duro).
 */
import { DENY } from './sandbox-core.ts'
import { runScript } from './sandbox.ts'
import { checkOps } from './verify.ts'
import type { World } from './world.ts'

type Req =
  | { mode: 'validate'; code: string }
  | { mode: 'run'; code: string; world: World | null }

const AsyncFunction = Object.getPrototypeOf(async function () {})
  .constructor as new (code: string) => unknown

export function validateScript(code: string): string | null {
  if (code.trim() === '') return 'script vacío'
  const denied = DENY.exec(code)
  if (denied) return `token prohibido: ${denied[0]}`
  const bad = checkOps(code)
  if (bad) return bad
  try {
    new AsyncFunction(code)
  } catch (e) {
    return `no parsea: ${e instanceof Error ? e.message : String(e)}`
  }
  return null
}

async function main() {
  const req = JSON.parse(await Bun.stdin.text()) as Req
  const err = validateScript(req.code)
  if (err) return { ok: false, error: err }
  if (req.mode === 'validate') return { ok: true }
  const r = await runScript(req.code, req.world)
  return r.ok ? { ok: true, result: r.result } : { ok: false, error: r.error }
}

if (import.meta.main) {
  process.stdout.write(JSON.stringify(await main()))
  process.exit(0)
}
