import { Chip, EmptyState, Tile } from '@wefaber/ui'
import { useState } from 'react'
import { Chart, type Line } from '../components/Chart'
import {
  flattenConfig,
  fmtGb,
  fmtLoss,
  fmtLr,
  fmtPpl,
  fmtTps,
} from '../lib/format'
import { useRuns, useRunsMetrics } from '../lib/hooks'
import { hrefCompare, hrefRun, navigate } from '../lib/router'
import { last, points, type Field } from '../lib/series'
import type { Split } from '../../shared/types'

const PALETTE = [
  '--accent',
  '--warning',
  '--success',
  '--review',
  '--danger',
  '--orb-flow',
]

const METRICS: {
  id: string
  label: string
  field: Field
  split: Split
  format: (v: number) => string
}[] = [
  {
    id: 'val-loss',
    label: 'Loss val',
    field: 'loss',
    split: 'val',
    format: fmtLoss,
  },
  {
    id: 'train-loss',
    label: 'Loss train',
    field: 'loss',
    split: 'train',
    format: fmtLoss,
  },
  {
    id: 'val-ppl',
    label: 'Perplexity val',
    field: 'ppl',
    split: 'val',
    format: fmtPpl,
  },
  {
    id: 'lr',
    label: 'Learning rate',
    field: 'lr',
    split: 'train',
    format: fmtLr,
  },
  {
    id: 'tps',
    label: 'Tokens/s',
    field: 'tokens_per_s',
    split: 'train',
    format: fmtTps,
  },
  {
    id: 'vram',
    label: 'VRAM',
    field: 'vram_gb',
    split: 'train',
    format: fmtGb,
  },
]

export function ComparePage({ ids }: { ids: string[] }) {
  const runs = useRuns(10_000)
  const { data } = useRunsMetrics(ids)
  const [metricId, setMetricId] = useState(METRICS[0]!.id)
  const metric = METRICS.find((m) => m.id === metricId) ?? METRICS[0]!

  const toggle = (id: string) =>
    navigate(
      hrefCompare(
        ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id],
      ),
    )

  const lines: Line[] = ids.map((id, i) => ({
    label: id,
    color: PALETTE[i % PALETTE.length]!,
    points: points(data[id] ?? [], metric.split, metric.field),
  }))

  const configs = ids.map((id) =>
    flattenConfig(
      runs.state === 'ready'
        ? runs.data.find((r) => r.id === id)?.config
        : null,
    ),
  )
  const keys = [...new Set(configs.flatMap((c) => Object.keys(c)))].filter(
    (k) => new Set(configs.map((c) => c[k])).size > 1,
  )

  return (
    <div className="flex flex-col gap-(--gutter)">
      <Tile title="Comparar runs">
        {runs.state === 'ready' && runs.data.length === 0 && (
          <EmptyState>No hay runs para comparar todavía.</EmptyState>
        )}
        {runs.state === 'error' && (
          <EmptyState>
            No se pudo leer la lista de runs ({runs.message}).
          </EmptyState>
        )}
        {runs.state === 'ready' && runs.data.length > 0 && (
          <>
            <p className="mb-2 text-meta text-muted">
              Elegí dos o más runs para superponer.
            </p>
            <div className="flex flex-wrap gap-2">
              {runs.data.map((r) => (
                <Chip
                  key={r.id}
                  selected={ids.includes(r.id)}
                  onClick={() => toggle(r.id)}
                >
                  {r.id}
                </Chip>
              ))}
            </div>
          </>
        )}
      </Tile>

      {ids.length < 2 ? (
        <EmptyState>
          Elegí al menos dos runs arriba para ver las curvas superpuestas.
        </EmptyState>
      ) : (
        <>
          <div
            role="tablist"
            aria-label="Métrica"
            className="flex flex-wrap gap-2"
          >
            {METRICS.map((m) => (
              <Chip
                key={m.id}
                role="tab"
                selected={metricId === m.id}
                onClick={() => setMetricId(m.id)}
              >
                {m.label}
              </Chip>
            ))}
          </div>
          <Chart
            title={metric.label}
            lines={lines}
            format={metric.format}
            height={380}
          />
          <Tile title="Último valor">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-body">
                <thead className="text-meta text-muted">
                  <tr>
                    <th className="py-1 pr-4 font-normal">Run</th>
                    <th className="py-1 pr-4 font-normal">Paso</th>
                    <th className="py-1 pr-4 font-normal">Loss train</th>
                    <th className="py-1 pr-4 font-normal">Loss val</th>
                    <th className="py-1 pr-4 font-normal">Perplexity val</th>
                    <th className="py-1 pr-4 font-normal">Tokens/s</th>
                    <th className="py-1 font-normal">VRAM</th>
                  </tr>
                </thead>
                <tbody className="font-mono">
                  {ids.map((id) => {
                    const ms = data[id] ?? []
                    const tr = last(ms, 'train')
                    const va = last(ms, 'val')
                    const lt = ms.at(-1)
                    return (
                      <tr key={id}>
                        <td className="py-1 pr-4">
                          <a href={hrefRun(id)} className="hover:text-accent">
                            {id}
                          </a>
                        </td>
                        <td className="py-1 pr-4">{lt?.step ?? '—'}</td>
                        <td className="py-1 pr-4">
                          {tr ? fmtLoss(tr.loss) : '—'}
                        </td>
                        <td className="py-1 pr-4">
                          {va ? fmtLoss(va.loss) : '—'}
                        </td>
                        <td className="py-1 pr-4">
                          {va ? fmtPpl(va.ppl) : '—'}
                        </td>
                        <td className="py-1 pr-4">
                          {lt ? fmtTps(lt.tokens_per_s) : '—'}
                        </td>
                        <td className="py-1">{lt ? fmtGb(lt.vram_gb) : '—'}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </Tile>
          {keys.length > 0 && (
            <Tile title="Hiperparámetros que cambian">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-body">
                  <thead className="text-meta text-muted">
                    <tr>
                      <th className="py-1 pr-4 font-normal">Run</th>
                      {keys.map((k) => (
                        <th key={k} className="py-1 pr-4 font-normal">
                          {k}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="font-mono">
                    {ids.map((id, i) => (
                      <tr key={id}>
                        <td className="py-1 pr-4">{id}</td>
                        {keys.map((k) => (
                          <td key={k} className="py-1 pr-4">
                            {configs[i]?.[k] ?? '—'}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Tile>
          )}
        </>
      )}
    </div>
  )
}
