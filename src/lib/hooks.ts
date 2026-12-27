import { useEffect, useState } from 'react'
import { append } from '../../shared/history'
import type { GpuState, Metric, RunSummary } from '../../shared/types'
import { fetchGpu, fetchRuns } from './api'

/** Training points the training page asks for. Every validation comes, whatever this says. */
export const POINTS = 1500

/** Unix seconds, refreshed every `everyMs`. */
export function useNow(everyMs = 2000): number {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now() / 1000), everyMs)
    return () => clearInterval(id)
  }, [everyMs])
  return now
}

export type Loadable<T> =
  | { state: 'loading' }
  | { state: 'error'; message: string }
  | { state: 'ready'; data: T }

/** Run list, refreshed every `everyMs`. */
export function useRuns(everyMs = 3000): Loadable<RunSummary[]> {
  const [value, setValue] = useState<Loadable<RunSummary[]>>({
    state: 'loading',
  })
  useEffect(() => {
    const ctrl = new AbortController()
    const load = () =>
      fetchRuns(ctrl.signal)
        .then((data) => setValue({ state: 'ready', data }))
        .catch((e: unknown) => {
          if (ctrl.signal.aborted) return
          setValue({
            state: 'error',
            message: e instanceof Error ? e.message : String(e),
          })
        })
    void load()
    const id = setInterval(() => void load(), everyMs)
    return () => {
      ctrl.abort()
      clearInterval(id)
    }
  }, [everyMs])
  return value
}

/** The graphics card, read again every `everyMs` while the tab is on the screen. Null when it cannot be read. */
export function useGpu(everyMs = 3000): GpuState | null {
  const [gpu, setGpu] = useState<GpuState | null>(null)
  useEffect(() => {
    const ctrl = new AbortController()
    const load = () => {
      if (document.hidden) return
      fetchGpu(ctrl.signal).then(setGpu, () => {
        if (!ctrl.signal.aborted) setGpu(null)
      })
    }
    load()
    const id = setInterval(load, everyMs)
    return () => {
      ctrl.abort()
      clearInterval(id)
    }
  }, [everyMs])
  return gpu
}

export type StreamStatus = 'connecting' | 'open' | 'error'

type Streams = {
  data: Record<string, Metric[]>
  status: Record<string, StreamStatus>
}

function withLines(data: Streams['data'], batch: Streams['data']) {
  const next = { ...data }
  for (const [id, lines] of Object.entries(batch)) {
    const list = [...(next[id] ?? [])]
    for (const metric of lines) append(list, metric)
    next[id] = list
  }
  return next
}

/**
 * Follows `/api/runs/:id/stream` for each id. `history` replaces the series,
 * `metric` events are buffered and flushed every 100 ms so a fast trainer does
 * not re-render per line. EventSource reconnects on its own; the server then
 * replays history, which replaces what we had. `points`: at most this many
 * training points of history, each the mean of its neighbours.
 */
export function useRunsMetrics(ids: string[], points?: number): Streams {
  const key = ids.join('\n')
  const [streams, setStreams] = useState<Streams>({ data: {}, status: {} })

  useEffect(() => {
    const list = key ? key.split('\n') : []
    const pending: Record<string, Metric[]> = {}
    let timer: ReturnType<typeof setTimeout> | undefined

    const flush = () => {
      timer = undefined
      const batch = { ...pending }
      for (const id of Object.keys(pending)) delete pending[id]
      setStreams((prev) => ({ ...prev, data: withLines(prev.data, batch) }))
    }

    const setStatus = (id: string, s: StreamStatus) =>
      setStreams((prev) => ({ ...prev, status: { ...prev.status, [id]: s } }))

    const sources = list.map((id) => {
      const query = points ? `?points=${points}` : ''
      const es = new EventSource(
        `/api/runs/${encodeURIComponent(id)}/stream${query}`,
      )
      es.onopen = () => setStatus(id, 'open')
      es.onerror = () => setStatus(id, 'error')
      es.addEventListener('history', (e) => {
        pending[id] = []
        const arr = JSON.parse((e as MessageEvent<string>).data) as Metric[]
        setStreams((prev) => ({ ...prev, data: { ...prev.data, [id]: arr } }))
      })
      es.addEventListener('reset', () => {
        pending[id] = []
        setStreams((prev) => ({ ...prev, data: { ...prev.data, [id]: [] } }))
      })
      es.addEventListener('metric', (e) => {
        const m = JSON.parse((e as MessageEvent<string>).data) as Metric
        ;(pending[id] ??= []).push(m)
        timer ??= setTimeout(flush, 100)
      })
      return es
    })

    return () => {
      for (const es of sources) es.close()
      clearTimeout(timer)
    }
  }, [key, points])

  return streams
}
