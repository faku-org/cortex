/**
 * Puente CLI para el runtime en Python (fase 5). Lee un JSON por stdin y escribe un JSON por stdout.
 *
 *   {"mode":"validate","code":"..."}              -> {"ok":bool,"error"?:string}
 *   {"mode":"run","code":"...","world":{...}|null,"wegraph"?:{...}}
 *     -> {"ok":bool,"result"?:..,"error"?:string,"wegraph"?:{...}}
 *
 * `validate` NO ejecuta: compila el script como cuerpo de función async (parsea) y solo admite
 * `codemode.<ruta>` que esté en `client.d.ts` / `wegraph-client.d.ts` (`ALLOWED_OPS`) y sin tokens
 * prohibidos del sandbox.
 * `run` valida y después ejecuta con el mismo sandbox que `verify.ts` (QuickJS en Worker, deadline duro).
 * Si recibe `wegraph` (estado del grafo de memoria), el script puede usar `codemode.wegraph.*`
 * (lectura y `proposals.update` / `proposals.confirm`) y el estado actualizado vuelve en `wegraph`.
 */
import { DENY, runScript } from './sandbox.ts'
import { checkOps } from './verify.ts'
import { EMPTY_WORLD } from './world.ts'
import type { World } from './world.ts'
import type { WgState } from './wegraph.ts'

type Req =
  | { mode: 'validate'; code: string }
  | {
      mode: 'run'
      code: string
      world: World | null
      wegraph?: WgState | null
    }

const AsyncFunction = Object.getPrototypeOf(async function () {})
  .constructor as new (code: string) => unknown

const EMPTY_NUMERIC =
  /\b(BigInt|Number|parseInt|parseFloat)\s*\(\s*(?:""|'')\s*\)/
const EMPTY_NUMERIC_TPL = /\b(BigInt|Number|parseInt|parseFloat)\s*\(\s*``\s*\)/

export function validateScript(code: string): string | null {
  if (code.trim() === '') return 'script vacío'
  const emptyNum = code.match(EMPTY_NUMERIC) ?? code.match(EMPTY_NUMERIC_TPL)
  if (emptyNum) return `literal numérico vacío en ${emptyNum[1]}`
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
  const world =
    req.world || req.wegraph
      ? {
          ...(req.world ?? EMPTY_WORLD),
          ...(req.wegraph ? { wegraph: req.wegraph } : {}),
        }
      : null
  const r = await runScript(req.code, world)
  const out = r.ok
    ? { ok: true, result: r.result }
    : { ok: false, error: r.error }
  return req.wegraph && world?.wegraph
    ? { ...out, wegraph: world.wegraph }
    : out
}

if (import.meta.main) {
  process.stdout.write(JSON.stringify(await main()))
  process.exit(0)
}
