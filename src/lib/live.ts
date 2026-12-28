import { useEffect, useRef, useState } from 'react'
import type { LiveEvent, LiveExample, LiveModel } from '../../shared/types'
import {
  delayFor,
  emptyTrace,
  reduceTrace,
  type Speed,
  type Trace,
} from './trace'

export * from './trace'

export type LiveStatus = 'idle' | 'running' | 'done' | 'error'

/**
 * Opens `/api/live/run` and plays its events into a `Trace`. Events arrive
 * fast (a run takes about a second); at `lenta` they are queued and shown one
 * by one. A new `ask` closes the previous stream and clears the trace.
 */
export function useLiveRun(speed: Speed) {
  const [trace, setTrace] = useState<Trace>(emptyTrace)
  const [status, setStatus] = useState<LiveStatus>('idle')
  const queue = useRef<LiveEvent[]>([])
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const source = useRef<EventSource | null>(null)
  const speedRef = useRef(speed)
  useEffect(() => {
    speedRef.current = speed
  }, [speed])

  const pump = () => {
    if (timer.current !== undefined) return
    const ev = queue.current[0]
    if (!ev) return
    timer.current = setTimeout(
      () => {
        timer.current = undefined
        const next = queue.current.shift()
        if (next) {
          setTrace((t) => reduceTrace(t, next))
          if (next.type === 'done') setStatus('done')
          if (next.type === 'error') setStatus('error')
        }
        pump()
      },
      delayFor(ev, speedRef.current),
    )
  }

  const stop = () => {
    source.current?.close()
    source.current = null
    clearTimeout(timer.current)
    timer.current = undefined
    queue.current = []
  }

  const ask = (run: string, prompt: string, copyCheck: boolean) => {
    stop()
    setTrace(emptyTrace)
    setStatus('running')
    const q = new URLSearchParams({ run, prompt, copy: copyCheck ? '1' : '0' })
    const es = new EventSource(`/api/live/run?${q}`)
    source.current = es
    es.addEventListener('live', (e) => {
      const ev = JSON.parse((e as MessageEvent<string>).data) as LiveEvent
      queue.current.push(ev)
      if (ev.type === 'done' || ev.type === 'error') {
        es.close()
        source.current = null
      }
      pump()
    })
    es.onerror = () => {
      if (source.current !== es) return
      es.close()
      source.current = null
      queue.current.push({
        type: 'error',
        message:
          'se cortó la conexión con el servidor. ¿Está corriendo bun run dev?',
      })
      pump()
    }
  }

  useEffect(() => stop, [])

  return { trace, status, ask }
}

/* ---------- Lists for the controls ---------- */

export function useLiveLists() {
  const [models, setModels] = useState<LiveModel[] | null>(null)
  const [examples, setExamples] = useState<LiveExample[]>([])
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    const ctrl = new AbortController()
    const get = async <T>(url: string): Promise<T> => {
      const res = await fetch(url, { signal: ctrl.signal })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      return (await res.json()) as T
    }
    Promise.all([
      get<LiveModel[]>('/api/live/models'),
      get<LiveExample[]>('/api/live/examples'),
    ])
      .then(([m, e]) => {
        setModels(m)
        setExamples(e)
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted)
          setError(e instanceof Error ? e.message : String(e))
      })
    return () => ctrl.abort()
  }, [])
  return { models, examples, error }
}
