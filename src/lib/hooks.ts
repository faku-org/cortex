import { useEffect, useState } from 'react'
import type { Metric, RunSummary } from '../../shared/types'
import { fetchRuns } from './api'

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

export type StreamStatus = 'connecting' | 'open' | 'error'

type Streams = {
  data: Record<string, Metric[]>
  status: Record<string, StreamStatus>
}

/**
 * Follows `/api/runs/:id/stream` for each id. `history` replaces the series,
 * `metric` events are buffered and flushed every 100 ms so a fast trainer does
 * not re-render per line. EventSource reconnects on its own; the server then
 * replays history, which replaces what we had.
 */
export function useRunsMetrics(ids: string[]): Streams {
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
      setStreams((prev) => {
        const data = { ...prev.data }
        for (const [id, add] of Object.entries(batch)) {
          data[id] = [...(data[id] ?? []), ...add]
        }
        return { ...prev, data }
      })
    }

    const setStatus = (id: string, s: StreamStatus) =>
      setStreams((prev) => ({ ...prev, status: { ...prev.status, [id]: s } }))

    const sources = list.map((id) => {
      const es = new EventSource(`/api/runs/${encodeURIComponent(id)}/stream`)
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
  }, [key])

  return streams
}
