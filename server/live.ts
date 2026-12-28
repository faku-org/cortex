import { readdir } from 'node:fs/promises'
import { join } from 'node:path'
import type { LiveEvent, LiveExample, LiveModel } from '../shared/types'
import { validId } from './runs'

type Raw = LiveEvent & { id?: string }

/** One request to `live.py`: a router run, or one instrumented pass (`kind: 'inspect'`). */
export type LiveRequest =
  | { run: string; prompt: string; copy_check: boolean }
  | { kind: 'inspect'; run: string; prompt?: string; ids?: number[] }
type Listener = (ev: LiveEvent) => void

/**
 * One long-lived `train/live.py` process. Requests are queued: the GPU runs one
 * question at a time, and the model stays loaded between questions. If the
 * process dies, the next request starts a new one.
 */
export class LiveWorker {
  private proc: ReturnType<typeof Bun.spawn> | null = null
  private listeners = new Map<string, Listener>()
  private queue: Promise<void> = Promise.resolve()
  private seq = 0

  private cmd: string[]
  private cwd: string

  constructor(cmd: string[], cwd: string) {
    this.cmd = cmd
    this.cwd = cwd
  }

  private start() {
    if (this.proc && this.proc.exitCode === null) return this.proc
    const proc = Bun.spawn(this.cmd, {
      cwd: this.cwd,
      stdin: 'pipe',
      stdout: 'pipe',
      stderr: 'inherit',
    })
    this.proc = proc
    void this.read(proc.stdout as ReadableStream<Uint8Array>)
    void proc.exited.then(() => {
      for (const [, l] of this.listeners)
        l({ type: 'error', message: 'el proceso del modelo se cerró' })
      this.listeners.clear()
      if (this.proc === proc) this.proc = null
    })
    return proc
  }

  private async read(stream: ReadableStream<Uint8Array>) {
    const dec = new TextDecoder()
    let buf = ''
    for await (const chunk of stream) {
      buf += dec.decode(chunk, { stream: true })
      let nl: number
      while ((nl = buf.indexOf('\n')) !== -1) {
        const line = buf.slice(0, nl).trim()
        buf = buf.slice(nl + 1)
        if (!line) continue
        let ev: Raw
        try {
          ev = JSON.parse(line) as Raw
        } catch {
          continue
        }
        const { id, ...rest } = ev
        if (id) this.listeners.get(id)?.(rest as LiveEvent)
      }
    }
  }

  /** Runs one question; `onEvent` gets every step and ends with `done` or `error`. */
  run(req: LiveRequest, onEvent: Listener): Promise<void> {
    const task = () =>
      new Promise<void>((resolve) => {
        const id = `r${++this.seq}`
        this.listeners.set(id, (ev) => {
          onEvent(ev)
          if (ev.type === 'done' || ev.type === 'error') {
            this.listeners.delete(id)
            resolve()
          }
        })
        try {
          const proc = this.start()
          const stdin = proc.stdin as import('bun').FileSink
          stdin.write(JSON.stringify({ id, ...req }) + '\n')
          stdin.flush()
        } catch (e) {
          this.listeners.delete(id)
          onEvent({
            type: 'error',
            message: `no se pudo lanzar el modelo: ${e instanceof Error ? e.message : String(e)}`,
          })
          resolve()
        }
      })
    const next = this.queue.then(task)
    this.queue = next
    return next
  }

  stop() {
    this.proc?.kill()
    this.proc = null
  }
}

/** Runs that can be driven live: a router checkpoint plus its calibration. */
export async function listLiveModels(runsDir: string): Promise<LiveModel[]> {
  let entries
  try {
    entries = await readdir(runsDir, { withFileTypes: true })
  } catch {
    return []
  }
  const out: LiveModel[] = []
  for (const e of entries) {
    if (!e.isDirectory() || !validId(e.name)) continue
    const dir = join(runsDir, e.name)
    const ok =
      (await Bun.file(join(dir, 'ckpt', 'best.pt')).exists()) &&
      (await Bun.file(join(dir, 'calibration.json')).exists())
    if (ok)
      out.push({
        id: e.name,
        graph: e.name.startsWith('rules-') ? 'reglas' : 'general',
      })
  }
  return out.sort((a, b) => a.id.localeCompare(b.id))
}

const GROUPS = [
  ['vistas', 'Regla que vio al entrenar'],
  ['nuevas', 'Regla nueva (solo en el grafo)'],
  ['inexistentes', 'Regla que no existe'],
  ['forma_nueva', 'Regla con otra forma'],
] as const

/** A few questions per test set of the references experiment. */
export async function listLiveExamples(
  dataDir: string,
  perGroup = 3,
): Promise<LiveExample[]> {
  const out: LiveExample[] = []
  for (const [file, group] of GROUPS) {
    const f = Bun.file(join(dataDir, `test-${file}.jsonl`))
    if (!(await f.exists())) continue
    const seen = new Set<string>()
    for (const line of (await f.text()).split('\n')) {
      if (!line.trim()) continue
      const ex = JSON.parse(line) as {
        prompt: string
        target_action: string
        rule?: { name: string }
        verify: { expected?: { value?: unknown } }
      }
      const key = ex.rule?.name ?? ex.prompt
      if (seen.has(key)) continue
      seen.add(key)
      const v = ex.verify.expected?.value
      out.push({
        group,
        prompt: ex.prompt,
        expected:
          ex.target_action === 'abstain' || v === undefined ? null : String(v),
      })
      if (seen.size >= perGroup) break
    }
  }
  return out
}
