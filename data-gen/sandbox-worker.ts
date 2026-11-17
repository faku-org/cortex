import { evalInContext } from './sandbox-core.ts'
import type { World } from './world.ts'

declare const self: Worker

self.onmessage = async (
  e: MessageEvent<{ code: string; world: World | null; timeoutMs: number }>,
) => {
  const { code, world, timeoutMs } = e.data
  self.postMessage(await evalInContext(code, world, timeoutMs))
}
