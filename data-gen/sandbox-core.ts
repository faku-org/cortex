import vm from 'node:vm'
import { createHost, EMPTY_WORLD } from './world.ts'
import type { World } from './world.ts'

export type RunResult =
  | { ok: true; result: unknown }
  | { ok: false; error: string }

/** Filtro rápido previo al sandbox. No es el límite de seguridad: ese es el contexto vm. */
export const DENY =
  /\b(process|Bun|require|import|fetch|eval|Function|globalThis|WebSocket|XMLHttpRequest|setTimeout|setInterval|constructor|__proto__)\b/

/**
 * Corre `code` (cuerpo de función async, como en Code Mode) en un contexto vm nuevo, sin
 * objetos del realm del host: el mundo entra como JSON y el host mock se construye adentro.
 * `eval` / `new Function` están apagados. Un bucle infinito después de un await no lo corta
 * esta función: para eso está `runScript` (Worker con terminate).
 */
export async function evalInContext(
  code: string,
  world: World | null,
  timeoutMs: number,
): Promise<RunResult> {
  const denied = DENY.exec(code)
  if (denied) return { ok: false, error: `token prohibido: ${denied[0]}` }
  const ctx = vm.createContext(
    {},
    { codeGeneration: { strings: false, wasm: false } },
  )
  const src = `"use strict";
const console = { log() {}, warn() {}, error() {} };
const createHost = ${createHost.toString()};
const codemode = createHost(JSON.parse(${JSON.stringify(JSON.stringify(world ?? EMPTY_WORLD))}));
(async () => {
  const __run = async () => {
${code}
  };
  const __r = await __run();
  return JSON.stringify(__r === undefined ? null : __r);
})()`
  try {
    const out = (await vm.runInContext(src, ctx, {
      timeout: timeoutMs,
    })) as string
    return { ok: true, result: JSON.parse(out) }
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) }
  }
}
