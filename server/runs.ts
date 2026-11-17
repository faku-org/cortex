import { readdir, stat } from 'node:fs/promises'
import { join } from 'node:path'
import type { Metric, RunConfig, RunSummary } from '../shared/types'
import { parseMetrics, splitLines } from './jsonl'

const ID_RE = /^[A-Za-z0-9_][A-Za-z0-9._-]*$/

/** Run ids are folder names; reject anything that could leave `runsDir`. */
export function validId(id: string): boolean {
  return ID_RE.test(id) && id.length <= 128
}

export function metricsPath(runsDir: string, id: string): string {
  return join(runsDir, id, 'metrics.jsonl')
}

async function readConfig(
  runsDir: string,
  id: string,
): Promise<RunConfig | null> {
  try {
    const v: unknown = await Bun.file(join(runsDir, id, 'config.json')).json()
    return typeof v === 'object' && v !== null ? (v as RunConfig) : null
  } catch {
    return null
  }
}

/** Reads the full history. A half-written last line is ignored. */
export async function readMetrics(
  runsDir: string,
  id: string,
): Promise<Metric[]> {
  const file = Bun.file(metricsPath(runsDir, id))
  if (!(await file.exists())) return []
  const { lines } = splitLines(await file.text())
  return parseMetrics(lines)
}

export async function runExists(runsDir: string, id: string): Promise<boolean> {
  try {
    return (await stat(join(runsDir, id))).isDirectory()
  } catch {
    return false
  }
}

export async function listRuns(runsDir: string): Promise<RunSummary[]> {
  let entries
  try {
    entries = await readdir(runsDir, { withFileTypes: true })
  } catch {
    return []
  }
  const runs = await Promise.all(
    entries
      .filter((e) => e.isDirectory() && validId(e.name))
      .map(async (e): Promise<RunSummary> => {
        const metrics = await readMetrics(runsDir, e.name)
        const last = metrics.at(-1)
        let updatedAt: number
        try {
          updatedAt = (await stat(metricsPath(runsDir, e.name))).mtimeMs / 1000
        } catch {
          updatedAt = (await stat(join(runsDir, e.name))).mtimeMs / 1000
        }
        return {
          id: e.name,
          config: await readConfig(runsDir, e.name),
          points: metrics.length,
          lastStep: last?.step ?? null,
          lastT: last?.t ?? null,
          updatedAt,
        }
      }),
  )
  return runs.sort((a, b) => b.updatedAt - a.updatedAt)
}
