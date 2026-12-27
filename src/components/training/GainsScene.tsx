import { ArrowRight } from 'runeicons-react'
import { fineLoss, loss, whole } from '../../lib/numbers'
import { lately, type Stats } from '../../lib/stats'
import { NODES } from '../../orb/net'

/** Rows of the list, and how far back "lately" looks. */
const ROWS = 5
const BACK = 5000

export function GainsScene({ stats }: { stats: Stats }) {
  const { improvements, validations, val, trainLoss, step } = stats
  const recent = improvements
    .filter(({ from }) => from !== null)
    .slice(-ROWS)
    .reverse()
  const drop = lately(stats, BACK)
  const apart = val && trainLoss !== null ? val.loss - trainLoss : null
  return (
    <section id="mejoras" className="scene">
      <div className="stage gains">
        <h2 className="title">Mejoras</h2>
        <p className="lead">
          {validations === 0
            ? 'Todavía no hubo ninguna validación.'
            : `${whole(improvements.length)} de ${whole(validations)} validaciones superaron a todas las anteriores.`}
        </p>
        <p className="body">
          {improvements.length > NODES
            ? `Los puntos del orbe son las últimas ${NODES}.`
            : 'Cada una es un punto del orbe.'}{' '}
          Nacen en el centro y se alejan a medida que avanza el entrenamiento.
          Los cables las unen a las dos más cercanas que ya estaban.
        </p>
        <ol className="rules" aria-label={`Hasta el paso ${whole(step)}`}>
          {recent.map(({ step, loss: after, from }) => (
            <li key={step}>
              <strong>Paso {whole(step)}</strong>
              <span>
                <span className="sr-only">bajó </span>
                <span aria-hidden="true">−</span>
                {fineLoss(from! - after)}
              </span>
              <p>
                <span className="sr-only">de </span>
                {fineLoss(from)}
                <ArrowRight size={18} aria-hidden="true" />
                <span className="sr-only">a </span>
                <b>{fineLoss(after)}</b>
              </p>
            </li>
          ))}
        </ol>
        <dl className="facts">
          <div>
            <dt>Bajó en los últimos {whole(BACK)} pasos</dt>
            <dd>{loss(drop)}</dd>
          </div>
          <div>
            <dt>Validación por encima del entrenamiento</dt>
            <dd>{loss(apart)}</dd>
          </div>
        </dl>
      </div>
    </section>
  )
}
