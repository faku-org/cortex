import { Chip, EmptyState, Tile } from '@wefaber/ui'
import { ArrowLeft } from 'lucide-react'
import { useState } from 'react'
import { Chart } from '../components/Chart'
import { LiveBadge } from '../components/LiveBadge'
import {
  flattenConfig,
  fmtGb,
  fmtLoss,
  fmtLr,
  fmtPpl,
  fmtTps,
  LIVE_WINDOW_S,
} from '../lib/format'
import { useNow, useRuns, useRunsMetrics } from '../lib/hooks'
import { last, points } from '../lib/series'

const TABS = [
  { id: 'curves', label: 'Curvas' },
  { id: 'calibration', label: 'Calibración' },
  { id: 'abstention', label: 'Abstención vs precisión' },
] as const
type Tab = (typeof TABS)[number]['id']

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-card bg-surface-2 px-4 py-3">
      <div className="text-meta text-muted">{label}</div>
      <div className="font-mono text-h2">{value}</div>
    </div>
  )
}

export function RunPage({ id }: { id: string }) {
  const [tab, setTab] = useState<Tab>('curves')
  const { data, status } = useRunsMetrics([id])
  const metrics = data[id] ?? []
  const runs = useRuns(10_000)
  const config =
    runs.state === 'ready' ? runs.data.find((r) => r.id === id)?.config : null
  const now = useNow()

  const tr = last(metrics, 'train')
  const va = last(metrics, 'val')
  const latest = metrics.at(-1)
  const live = latest !== undefined && now - latest.t < LIVE_WINDOW_S
  const st = status[id]

  const both = (field: 'loss' | 'ppl') => [
    {
      label: 'train',
      color: '--accent',
      points: points(metrics, 'train', field),
    },
    {
      label: 'val',
      color: '--warning',
      points: points(metrics, 'val', field),
    },
  ]

  return (
    <div className="flex flex-col gap-(--gutter)">
      <Tile
        title={
          <span className="flex items-center gap-3">
            <a
              href="#/"
              aria-label="Volver a la lista de runs"
              className="text-muted hover:text-text"
            >
              <ArrowLeft size={18} aria-hidden />
            </a>
            <span className="font-mono">{id}</span>
          </span>
        }
        actions={<LiveBadge live={live} />}
      >
        {st === 'error' && metrics.length === 0 && (
          <EmptyState>
            No se pudo abrir el stream de este run. Se reintenta solo.
          </EmptyState>
        )}
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
          <Stat label="Paso" value={latest ? String(latest.step) : '—'} />
          <Stat label="Loss train" value={tr ? fmtLoss(tr.loss) : '—'} />
          <Stat label="Loss val" value={va ? fmtLoss(va.loss) : '—'} />
          <Stat label="Perplexity val" value={va ? fmtPpl(va.ppl) : '—'} />
          <Stat
            label="Tokens/s"
            value={latest ? fmtTps(latest.tokens_per_s) : '—'}
          />
          <Stat label="VRAM" value={latest ? fmtGb(latest.vram_gb) : '—'} />
        </div>
        {config && (
          <p className="mt-3 flex flex-wrap gap-x-4 gap-y-1 font-mono text-meta text-muted">
            {Object.entries(flattenConfig(config)).map(([k, v]) => (
              <span key={k}>
                {k}={v}
              </span>
            ))}
          </p>
        )}
      </Tile>

      <div role="tablist" aria-label="Vistas del run" className="flex gap-2">
        {TABS.map((t) => (
          <Chip
            key={t.id}
            role="tab"
            selected={tab === t.id}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </Chip>
        ))}
      </div>

      {tab === 'curves' && (
        <>
          <Chart
            title="Loss"
            lines={both('loss')}
            format={fmtLoss}
            height={340}
          />
          <div className="grid gap-(--gutter) xl:grid-cols-2">
            <Chart title="Perplexity" lines={both('ppl')} format={fmtPpl} />
            <Chart
              title="Learning rate"
              lines={[
                {
                  label: 'lr',
                  color: '--review',
                  points: points(metrics, 'train', 'lr'),
                },
              ]}
              format={fmtLr}
            />
            <Chart
              title="Tokens/s"
              lines={[
                {
                  label: 'tokens/s',
                  color: '--success',
                  points: points(metrics, 'train', 'tokens_per_s'),
                },
              ]}
              format={fmtTps}
            />
            <Chart
              title="VRAM"
              lines={[
                {
                  label: 'VRAM (GB)',
                  color: '--orb-flow',
                  points: points(metrics, 'train', 'vram_gb'),
                },
              ]}
              format={fmtGb}
            />
          </div>
        </>
      )}

      {tab === 'calibration' && (
        <Tile title="Calibración">
          <EmptyState>
            Todavía no hay datos de calibración. Llegan con el router de
            acciones (fase 5): acá va el diagrama de confiabilidad y el ECE por
            acción (answer, search, execute, abstain).
          </EmptyState>
        </Tile>
      )}

      {tab === 'abstention' && (
        <Tile title="Abstención vs precisión">
          <EmptyState>
            Todavía no hay datos de abstención. Llegan con la evaluación (fase
            6): acá va la curva de precisión según el umbral de abstención.
          </EmptyState>
        </Tile>
      )}
    </div>
  )
}
