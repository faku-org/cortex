import { stat } from 'node:fs/promises'
import type { Metric } from '../shared/types'
import { parseMetrics } from './jsonl'

const enc = new TextEncoder()
const dec = new TextDecoder()
const NL = 0x0a

export type StreamOptions = {
  path: string
  /** Poll interval in ms. */
  pollMs?: number
  /** Start at the end of the file instead of replaying history. */
  fromEnd?: boolean
  signal?: AbortSignal
}

function frame(event: string, data: unknown): Uint8Array {
  return enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
}

/**
 * SSE that follows a growing jsonl by byte offset. Only complete lines are
 * emitted; a fragment without newline is kept until its tail arrives.
 * Events: `history` (array, replay of what exists), `metric` (one object),
 * `reset` (file was truncated and is read again from 0). Comment frames every
 * 15 s keep proxies from closing an idle stream.
 */
export function followMetrics(opts: StreamOptions): ReadableStream<Uint8Array> {
  const { path, pollMs = 200, fromEnd = false, signal } = opts
  let timer: ReturnType<typeof setInterval> | undefined
  let beat: ReturnType<typeof setInterval> | undefined
  let closed = false

  const stop = () => {
    closed = true
    clearInterval(timer)
    clearInterval(beat)
  }

  return new ReadableStream<Uint8Array>({
    async start(ctrl) {
      let offset = 0 // bytes consumed as complete lines
      let pending = new Uint8Array(0) // partial line carried over
      let busy = false
      let first = true

      const send = (event: string, data: unknown) => {
        if (!closed) ctrl.enqueue(frame(event, data))
      }

      const poll = async () => {
        if (busy || closed) return
        busy = true
        const isFirst = first
        first = false
        try {
          let size: number
          try {
            size = (await stat(path)).size
          } catch {
            if (isFirst) send('history', [])
            return // file not created yet
          }
          if (size < offset + pending.length) {
            offset = 0
            pending = new Uint8Array(0)
            send('reset', {})
          }
          if (isFirst && fromEnd) {
            offset = size
            send('history', [])
            return
          }
          const from = offset + pending.length
          let metrics: Metric[] = []
          if (size > from) {
            const chunk = new Uint8Array(
              await Bun.file(path).slice(from, size).arrayBuffer(),
            )
            const buf = new Uint8Array(pending.length + chunk.length)
            buf.set(pending)
            buf.set(chunk, pending.length)
            const nl = buf.lastIndexOf(NL)
            if (nl === -1) {
              pending = buf
            } else {
              metrics = parseMetrics(
                dec.decode(buf.subarray(0, nl)).split('\n'),
              )
              pending = buf.slice(nl + 1)
              offset += nl + 1
            }
          }
          if (isFirst) send('history', metrics)
          else for (const m of metrics) send('metric', m)
        } catch {
          // transient read error: try again on the next tick
        } finally {
          busy = false
        }
      }

      signal?.addEventListener('abort', () => {
        stop()
        try {
          ctrl.close()
        } catch {
          // already closed
        }
      })

      ctrl.enqueue(enc.encode('retry: 1000\n\n'))
      await poll()
      if (closed) return
      timer = setInterval(() => void poll(), pollMs)
      beat = setInterval(() => {
        try {
          ctrl.enqueue(enc.encode(': ping\n\n'))
        } catch {
          stop()
        }
      }, 15_000)
    },
    cancel() {
      stop()
    },
  })
}
