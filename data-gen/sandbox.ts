import {
  DEFAULT_LIMITS,
  type HostApi,
  type RunResult as QjsResult,
} from '@wefaber/codemode'
import {
  createQuickJsSandbox,
  runSandboxed,
} from '@wefaber/codemode-sandbox-quickjs'
import { createHost, EMPTY_WORLD } from './world.ts'
import type { World } from './world.ts'

export type RunResult =
  | { ok: true; result: unknown }
  | { ok: false; error: string }

/** Filtro rápido previo al sandbox. No es el límite de seguridad: ese es QuickJS en su Worker. */
export const DENY =
  /\b(process|Bun|require|import|fetch|eval|Function|globalThis|WebSocket|XMLHttpRequest|setTimeout|setInterval|constructor|__proto__)\b/

let sandbox: ReturnType<typeof createQuickJsSandbox> | null = null
const quickjs = () => (sandbox ??= createQuickJsSandbox())

function parseResult(r: QjsResult): RunResult {
  if (!r.ok) {
    const timeout = r.error.message.toLowerCase()
    return {
      ok: false,
      error:
        timeout.includes('interrupt') || r.error.code === 'TIMEOUT'
          ? 'timeout'
          : r.error.message,
    }
  }
  try {
    return { ok: true, result: JSON.parse(r.result) }
  } catch {
    return { ok: false, error: 'resultado no es JSON' }
  }
}

function hostOf(world: World | null): HostApi {
  return createHost(world ?? EMPTY_WORLD) as unknown as HostApi
}

/**
 * Ejecuta un script no confiable (salida del modelo) en QuickJS (wasm) dentro de un Bun Worker,
 * con deadline duro al terminar el Worker. El mundo entra por el host `codemode` (sin red ni archivos).
 */
export async function runScript(
  code: string,
  world: World | null,
  timeoutMs = 2000,
): Promise<RunResult> {
  const denied = DENY.exec(code)
  if (denied) return { ok: false, error: `token prohibido: ${denied[0]}` }
  const r = await quickjs().run({
    code,
    name: 'codemode',
    host: hostOf(world),
    limits: { timeoutMs },
  })
  return parseResult(r)
}

/**
 * Ejecuta un script de referencia generado por nosotros (confiable) en QuickJS en proceso:
 * sin Worker, para que generar miles de ejemplos no pague el arranque de un Worker por script.
 */
export async function runScriptTrusted(
  code: string,
  world: World | null,
): Promise<RunResult> {
  const r = await runSandboxed(
    code,
    hostOf(world),
    {
      ...DEFAULT_LIMITS,
      timeoutMs: 5000,
    },
    { name: 'codemode' },
  )
  return parseResult(r)
}
