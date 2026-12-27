import type { ReactNode } from 'react'
import { large } from '../../lib/amounts'
import { loss, perplexity, whole } from '../../lib/numbers'
import { REFERENCE } from '../../lib/reference'
import { hrefCompare } from '../../lib/router'
import type { Contender } from '../../lib/contender'
import { LEAD, RIVAL } from '../../orb/frame'

interface CompareProps {
  run: Contender
  rival: Contender | null
  /** What it can be compared with. */
  options: readonly string[]
  onRival: (id: string) => void
}

function verdict(run: Contender, rival: Contender | null): string {
  if (!rival) return 'Todavía no hay otro run entrenado con los mismos textos.'
  if (!run.best || !rival.best) return 'Falta una validación para comparar.'
  const apart = run.best.loss - rival.best.loss
  if (Math.abs(apart) < 0.005) return 'Los dos llegaron a la misma loss.'
  const winner = apart < 0 ? run : rival
  return `${winner.id} llegó más bajo, por ${loss(Math.abs(apart))}.`
}

/** Two orbs of the same glass. The brighter one is the run with the lower loss. */
export function CompareScene(props: CompareProps) {
  const { run, rival, options, onRival } = props
  const rows: { name: string; of: (one: Contender) => ReactNode }[] = [
    { name: 'Mejor loss', of: ({ best }) => <b>{loss(best?.loss)}</b> },
    { name: 'Perplejidad', of: ({ best }) => perplexity(best?.ppl) },
    { name: 'En el paso', of: ({ best }) => whole(best?.step) },
    { name: 'Tokens leídos', of: ({ tokens }) => large(tokens) },
    { name: 'Parámetros', of: ({ parameters }) => large(parameters) },
  ]
  if (rival?.sameStep !== undefined)
    rows.splice(3, 0, {
      name: `Mejor hasta el paso ${whole(run.steps)}`,
      of: (one) => loss(one === run ? run.best?.loss : one.sameStep),
    })
  return (
    <section id="comparar" className="scene">
      <div className="stage compare">
        <div className="slots" aria-hidden="true">
          <div className="slot" data-orb={LEAD} />
          <div className="slot" data-orb={RIVAL} hidden={!rival} />
        </div>
        <div className="head">
          <h2 className="title">Comparar</h2>
          <p className="lead">{verdict(run, rival)}</p>
        </div>
        <table className="versus">
          <thead>
            <tr>
              <td />
              <th scope="col">{run.id}</th>
              <th scope="col">{rival?.id ?? '—'}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ name, of }) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{of(run)}</td>
                <td>{rival ? of(rival) : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="rivals">
          {options.length > 1 && (
            <fieldset className="choice">
              <legend>Contra</legend>
              {options.map((id) => (
                <label key={id}>
                  <input
                    className="sr-only"
                    type="radio"
                    name="rival"
                    value={id}
                    checked={id === rival?.id}
                    onChange={() => onRival(id)}
                  />
                  {id}
                </label>
              ))}
            </fieldset>
          )}
          {rival?.documented && (
            <p className="note">
              Los números de {rival.id} salen de {REFERENCE.source}: su curva no
              está en este equipo. Validó sobre partes del texto elegidas al
              azar cada vez, con una variación de ±0,05, así que la comparación
              es aproximada.
            </p>
          )}
          {rival && !rival.documented && (
            <a className="link" href={hrefCompare([run.id, rival.id])}>
              Ver las curvas juntas y qué cambió en la configuración
            </a>
          )}
        </div>
      </div>
    </section>
  )
}
