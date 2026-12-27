import type { GpuState } from '../shared/types'

const FIELDS = [
  'name',
  'temperature.gpu',
  'power.draw',
  'power.limit',
  'utilization.gpu',
  'memory.used',
  'memory.total',
]
const COMMAND = [
  'nvidia-smi',
  `--query-gpu=${FIELDS.join(',')}`,
  '--format=csv,noheader,nounits',
]
/** However many tabs ask, the card is read this often (ms). */
const FRESH = 2000
const TIMEOUT = 3000

/** One line of nvidia-smi. What the card does not report ("[N/A]") is null. */
export function parseGpu(csv: string): GpuState | null {
  const [name, ...rest] = (csv.trim().split('\n')[0] ?? '')
    .split(',')
    .map((cell) => cell.trim())
  if (!name || rest.length !== FIELDS.length - 1) return null
  const number = (i: number) => {
    const value = Number.parseFloat(rest[i]!)
    return Number.isFinite(value) ? value : null
  }
  return {
    name,
    temperature: number(0),
    watts: number(1),
    wattsLimit: number(2),
    use: number(3),
    memoryUsed: number(4),
    memoryTotal: number(5),
  }
}

/** Reads the card, or null on a machine without one. */
export function gpuReader(command = COMMAND): () => Promise<GpuState | null> {
  let readAt = Number.NEGATIVE_INFINITY
  let state: Promise<GpuState | null> = Promise.resolve(null)
  const read = async () => {
    try {
      const child = Bun.spawn(command, {
        stdout: 'pipe',
        stderr: 'ignore',
        timeout: TIMEOUT,
      })
      const text = await new Response(child.stdout).text()
      return (await child.exited) === 0 ? parseGpu(text) : null
    } catch {
      return null // no nvidia-smi here
    }
  }
  return () => {
    if (performance.now() - readAt > FRESH) {
      readAt = performance.now()
      state = read()
    }
    return state
  }
}
