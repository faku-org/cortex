import type { RunSummary } from '../../shared/types'

export async function fetchRuns(signal?: AbortSignal): Promise<RunSummary[]> {
  const res = await fetch('/api/runs', { signal })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}
