import { evalInContext } from './sandbox-core.ts'
import type { RunResult } from './sandbox-core.ts'
import type { World } from './world.ts'

export type { RunResult }

/** Ejecuta un script no confiable (salida del modelo): Worker con terminate como deadline duro. */
export function runScript(
  code: string,
  world: World | null,
  timeoutMs = 2000,
): Promise<RunResult> {
  return new Promise((resolve) => {
    const worker = new Worker(new URL('./sandbox-worker.ts', import.meta.url))
    const done = (r: RunResult) => {
      clearTimeout(timer)
      worker.terminate()
      resolve(r)
    }
    const timer = setTimeout(
      () => done({ ok: false, error: 'timeout' }),
      timeoutMs + 1500,
    )
    worker.onmessage = (ev: MessageEvent<RunResult>) => done(ev.data)
    worker.onerror = (ev) =>
      done({ ok: false, error: ev.message || 'worker error' })
    worker.postMessage({ code, world, timeoutMs })
  })
}

/** Ejecuta un script de referencia generado por nosotros (confiable), sin Worker. */
export function runScriptTrusted(
  code: string,
  world: World | null,
): Promise<RunResult> {
  return evalInContext(code, world, 5000)
}
