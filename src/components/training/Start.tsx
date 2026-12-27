import { fmtAgo } from '../../lib/format'
import { span } from '../../lib/amounts'
import { loss, percent, whole } from '../../lib/numbers'
import { hrefRun } from '../../lib/router'
import type { Phase } from '../../lib/phase'
import type { Stats } from '../../lib/stats'
import { Name } from './Name'

interface StartProps {
  id: string | null
  /** Why there is nothing to show, when there is not. */
  problem: string | null
  stats: Stats
  phase: Phase
  now: number
}

function stateOf({ stats, phase, now }: StartProps): string {
  const ago = fmtAgo(now - (stats.lastT ?? now))
  if (phase === 'live') return 'entrenando ahora'
  if (phase === 'done') return `terminó ${ago}`
  return phase === 'stopped' ? `se cortó ${ago}` : 'esperando el primer paso'
}

export function Start(props: StartProps) {
  const { id, problem, stats, phase } = props
  const { step, maxSteps, best, improvements, progress } = stats
  const time =
    phase === 'live'
      ? { value: span(stats.secondsLeft), label: 'faltan, a este ritmo' }
      : { value: span(stats.activeSeconds), label: 'entrenando' }
  const figures = [
    { scene: 'curva', value: loss(best?.loss), label: 'mejor loss' },
    { scene: 'mejoras', value: whole(improvements.length), label: 'mejoras' },
    { scene: 'maquina', ...time },
  ] as const
  return (
    <section id="inicio" className="scene">
      <div className="stage home">
        <Name />
        <p className="summary" aria-live="polite">
          {problem ?? (
            <>
              <a className="link" href="#/runs">
                {id}
              </a>{' '}
              {stateOf(props)}
              <br />
              Paso {whole(step)}
              {maxSteps !== null && ` de ${whole(maxSteps)}`}
              {progress !== null && progress < 1 && ` (${percent(progress)})`}
            </>
          )}
        </p>
        <div className="modes">
          {figures.map(({ scene, value, label }) => (
            <a key={scene} href={hrefRun(id, scene)}>
              {value}
              <small>{label}</small>
            </a>
          ))}
        </div>
      </div>
    </section>
  )
}
