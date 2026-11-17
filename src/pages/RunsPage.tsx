import { Button, EmptyState, Tile } from '@wefaber/ui'
import { GitCompareArrows } from 'lucide-react'
import { useState } from 'react'
import { LiveBadge } from '../components/LiveBadge'
import { fmtAgo, fmtParams, LIVE_WINDOW_S } from '../lib/format'
import { useNow, useRuns } from '../lib/hooks'
import { hrefCompare, hrefRun, navigate } from '../lib/router'

export function RunsPage() {
  const runs = useRuns()
  const now = useNow()
  const [selected, setSelected] = useState<string[]>([])

  const toggle = (id: string) =>
    setSelected((s) =>
      s.includes(id) ? s.filter((x) => x !== id) : [...s, id],
    )

  return (
    <Tile
      title="Runs"
      actions={
        <Button
          variant="primary"
          disabled={selected.length < 2}
          onClick={() => navigate(hrefCompare(selected))}
        >
          <GitCompareArrows size={16} aria-hidden />
          Comparar ({selected.length})
        </Button>
      }
    >
      {runs.state === 'loading' && <p className="text-muted">Cargando…</p>}
      {runs.state === 'error' && (
        <EmptyState>
          No se pudo leer la lista de runs ({runs.message}). ¿Está corriendo el
          servidor? Probá con <code className="font-mono">bun run dev</code>.
        </EmptyState>
      )}
      {runs.state === 'ready' && runs.data.length === 0 && (
        <EmptyState>
          No hay runs todavía. Cuando el entrenador escriba{' '}
          <code className="font-mono">runs/&lt;id&gt;/metrics.jsonl</code>{' '}
          aparece acá. Para probar sin GPU:{' '}
          <code className="font-mono">bun scripts/fake-run.ts</code>.
        </EmptyState>
      )}
      {runs.state === 'ready' && runs.data.length > 0 && (
        <>
          <p className="mb-2 text-meta text-muted">
            {runs.data.length} {runs.data.length === 1 ? 'run' : 'runs'}
          </p>
          <ul className="flex flex-col gap-2">
            {runs.data.map((r) => {
              const live = now - r.updatedAt < LIVE_WINDOW_S && r.points > 0
              return (
                <li
                  key={r.id}
                  className="flex flex-wrap items-center gap-x-5 gap-y-1 rounded-card bg-surface-2 px-4 py-3"
                >
                  <input
                    type="checkbox"
                    aria-label={`Elegir ${r.id} para comparar`}
                    checked={selected.includes(r.id)}
                    onChange={() => toggle(r.id)}
                    className="size-4 accent-(--accent)"
                  />
                  <a
                    href={hrefRun(r.id)}
                    className="min-w-40 font-mono text-body-lg font-medium hover:text-accent"
                  >
                    {r.id}
                  </a>
                  <span className="text-body text-muted">
                    {fmtParams(r.config?.n_params)} params
                  </span>
                  <span className="text-body text-muted">
                    {r.lastStep === null ? 'sin pasos' : `paso ${r.lastStep}`}
                  </span>
                  <span className="text-body text-muted">
                    {fmtAgo(now - r.updatedAt)}
                  </span>
                  <span className="ml-auto">
                    <LiveBadge live={live} />
                  </span>
                </li>
              )
            })}
          </ul>
        </>
      )}
    </Tile>
  )
}
