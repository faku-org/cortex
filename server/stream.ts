import { stat } from 'node:fs/promises'
import { thin } from '../shared/history'
import type { Metric } from '../shared/types'
import { parseMetrics } from './jsonl'

const enc = new TextEncoder()
const dec = new TextDecoder()
const NL = 0x0a
/** Comment frames this often (ms) keep proxies from closing an idle stream. */
const PING = 15_000

export type StreamOptions = {
  path: string
  /** Poll interval in ms. */
  pollMs?: number
  /** Start at the end of the file instead of replaying history. */
  fromEnd?: boolean
  /** Send the history with at most this many training points (see `thin`). */
  points?: number
  signal?: AbortSignal
}

function frame(event: string, data: unknown): Uint8Array {
  return enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
}

/** Reads what was added to a jsonl. A fragment without newline is kept until its tail arrives. */
class Tail {
  private readonly path: string
  /** Bytes consumed as complete lines. */
  private offset = 0
  private pending = new Uint8Array(0)

  constructor(path: string) {
    this.path = path
  }

  /** Null while the file does not exist. */
  async size(): Promise<number | null> {
    return stat(this.path).then(
      ({ size }) => size,
      () => null,
    )
  }

  /** The file is shorter than what was read: it was written again from the start. */
  truncated(size: number): boolean {
    return size < this.offset + this.pending.length
  }

  jump(offset: number): void {
    this.offset = offset
    this.pending = new Uint8Array(0)
  }

  async read(size: number): Promise<Metric[]> {
    const from = this.offset + this.pending.length
    if (size <= from) return []
    const chunk = await Bun.file(this.path).slice(from, size).arrayBuffer()
    const buf = new Uint8Array(this.pending.length + chunk.byteLength)
    buf.set(this.pending)
    buf.set(new Uint8Array(chunk), this.pending.length)
    const nl = buf.lastIndexOf(NL)
    this.pending = buf.slice(nl + 1)
    if (nl === -1) return []
    this.offset += nl + 1
    return parseMetrics(dec.decode(buf.subarray(0, nl)).split('\n'))
  }
}

/** Turns each look at the file into events. */
class Follower {
  private readonly tail: Tail
  private readonly opts: StreamOptions
  private readonly send: (event: string, data: unknown) => void
  private busy = false
  private first = true

  constructor(
    opts: StreamOptions,
    send: (event: string, data: unknown) => void,
  ) {
    this.opts = opts
    this.send = send
    this.tail = new Tail(opts.path)
  }

  async poll(): Promise<void> {
    if (this.busy) return
    this.busy = true
    const isFirst = this.first
    this.first = false
    try {
      await this.look(isFirst)
    } catch {
      // transient read error: try again on the next tick
    } finally {
      this.busy = false
    }
  }

  private async look(isFirst: boolean): Promise<void> {
    const { tail, send } = this
    const { fromEnd, points } = this.opts
    const size = await tail.size()
    if (size === null || (isFirst && fromEnd)) {
      if (isFirst) send('history', [])
      if (size !== null) tail.jump(size)
      return
    }
    const again = tail.truncated(size)
    if (again) {
      tail.jump(0)
      send('reset', {})
    }
    const metrics = await tail.read(size)
    // Everything so far goes out as one `history`.
    if (isFirst || again)
      send('history', points ? thin(metrics, points) : metrics)
    else for (const metric of metrics) send('metric', metric)
  }
}

/**
 * SSE that follows a growing jsonl by byte offset. Only complete lines are
 * emitted. Events: `history` (array, replay of what exists), `metric` (one
 * object), `reset` (file was truncated; a new `history` with all of it follows).
 */
export function followMetrics(opts: StreamOptions): ReadableStream<Uint8Array> {
  const { pollMs = 200, signal } = opts
  const timers: ReturnType<typeof setInterval>[] = []
  let closed = false
  const stop = () => {
    closed = true
    timers.forEach(clearInterval)
  }

  return new ReadableStream<Uint8Array>({
    async start(ctrl) {
      const write = (bytes: Uint8Array) => {
        if (!closed) ctrl.enqueue(bytes)
      }
      const follower = new Follower(opts, (event, data) =>
        write(frame(event, data)),
      )
      signal?.addEventListener('abort', () => {
        if (closed) return
        stop()
        ctrl.close()
      })
      write(enc.encode('retry: 1000\n\n'))
      await follower.poll()
      if (closed) return
      timers.push(
        setInterval(() => void follower.poll(), pollMs),
        setInterval(() => write(enc.encode(': ping\n\n')), PING),
      )
    },
    cancel: stop,
  })
}
