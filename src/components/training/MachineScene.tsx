import type { GpuState } from '../../../shared/types'
import { gigabytes, large, span } from '../../lib/amounts'
import { whole } from '../../lib/numbers'
import type { Stats } from '../../lib/stats'

interface MachineProps {
  gpu: GpuState | null
  stats: Stats
}

const PAGES = [
  { href: '#/runs', label: 'Todos los runs' },
  { href: '#/live', label: 'Preguntarle' },
  { href: '#/inside', label: 'Por dentro' },
]

export function MachineScene({ gpu, stats }: MachineProps) {
  const { pauses } = stats
  const stopped = pauses.reduce((sum, { seconds }) => sum + seconds, 0)
  const card: [string, string][] = [
    ['Temperatura', `${whole(gpu?.temperature)} °C`],
    ['Uso', `${whole(gpu?.use)} %`],
    ['Potencia', `${whole(gpu?.watts)} de ${whole(gpu?.wattsLimit)} W`],
    [
      'Memoria',
      `${gigabytes(gpu?.memoryUsed ?? null)} de ${gigabytes(gpu?.memoryTotal ?? null)} GB`,
    ],
  ]
  const run: [string, string][] = [
    ['Tokens leídos', large(stats.tokens)],
    ['Tokens por segundo', whole(stats.tokensPerSecond)],
    ['Tiempo entrenando', span(stats.activeSeconds)],
    [
      'Cortes',
      pauses.length === 0
        ? 'ninguno'
        : `${pauses.length} (${span(stopped)} parado)`,
    ],
  ]
  return (
    <section id="maquina" className="scene">
      <div className="stage machine">
        <h2 className="title">Máquina</h2>
        <div>
          <p className="lead">
            {gpu
              ? gpu.name.replace('NVIDIA ', '')
              : 'Este equipo no informa su placa.'}
          </p>
          {gpu && <Facts rows={card} />}
        </div>
        <div>
          <p className="lead">El recorrido</p>
          <Facts rows={run} />
          <nav aria-label="Otras páginas">
            {PAGES.map(({ href, label }) => (
              <a key={href} className="link" href={href}>
                {label}
              </a>
            ))}
          </nav>
        </div>
      </div>
    </section>
  )
}

function Facts({ rows }: { rows: readonly [string, string][] }) {
  return (
    <dl className="facts">
      {rows.map(([name, value]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  )
}
