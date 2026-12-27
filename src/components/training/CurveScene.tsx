import { useState } from 'react'
import type { Metric } from '../../../shared/types'
import { loss, perplexity, rate, whole } from '../../lib/numbers'
import { curve, type Field } from '../../lib/curve'
import { until } from '../../lib/stats'
import { Plot } from './Plot'

const FIELDS: Record<
  Field,
  {
    label: string
    help: string
    format: (value: number | null | undefined) => string
    logarithmic: boolean
    /** Validation measures it too. */
    validated: boolean
  }
> = {
  loss: {
    label: 'Loss',
    help: 'Cuánto se equivoca al adivinar cómo sigue el texto. Más bajo es mejor.',
    format: loss,
    logarithmic: true,
    validated: true,
  },
  ppl: {
    label: 'Perplejidad',
    help: 'Entre cuántas opciones duda, en promedio, para seguir el texto. Más bajo es mejor.',
    format: perplexity,
    logarithmic: true,
    validated: true,
  },
  lr: {
    label: 'Aprendizaje',
    help: 'El learning rate: cuánto se mueven los pesos en cada paso. Sube al principio y después baja de a poco.',
    format: rate,
    logarithmic: false,
    validated: false,
  },
  tokens_per_s: {
    label: 'Velocidad',
    help: 'Tokens por segundo: cuánto texto lee la placa.',
    format: whole,
    logarithmic: false,
    validated: false,
  },
}
const NAMES = Object.keys(FIELDS) as Field[]

/** Points drawn for training. More than this is noise on noise. */
const DRAWN = 420
/** Places the slider can stop at. The last one is now. */
const STOPS = 400

interface CurveProps {
  metrics: Metric[]
  /** The step of the last line. */
  end: number
  /** The step on the page, or null for now. */
  moment: number | null
  onMoment: (step: number | null) => void
  /** The best of the run it is compared with. */
  level: { loss: number; ppl: number; name: string } | null
}

interface ReadingProps {
  field: Field
  step: number
  val: number | undefined
  train: number | undefined
  /** Steps in each point of the thin line. */
  stretch: number
}

/** The figures of one step, in words. */
function Reading({ field, step, val, train, stretch }: ReadingProps) {
  const { help, format, validated } = FIELDS[field]
  return (
    <div className="reading">
      <p className="lead">Paso {whole(step)}</p>
      <dl className="facts">
        {validated && (
          <div>
            <dt data-line="val">Validación</dt>
            <dd>{format(val)}</dd>
          </div>
        )}
        <div>
          <dt data-line="train">Entrenamiento</dt>
          <dd>{format(train)}</dd>
        </div>
      </dl>
      <p className="body">
        {help}
        {stretch > 1 &&
          ` La línea fina promedia tramos de ${whole(stretch)} pasos.`}
      </p>
    </div>
  )
}

interface FieldChoiceProps {
  field: Field
  onField: (field: Field) => void
}

function FieldChoice({ field, onField }: FieldChoiceProps) {
  return (
    <fieldset className="choice">
      <legend className="sr-only">Qué mirar</legend>
      {NAMES.map((name) => (
        <label key={name}>
          <input
            className="sr-only"
            type="radio"
            name="field"
            value={name}
            checked={name === field}
            onChange={() => onField(name)}
          />
          {FIELDS[name].label}
        </label>
      ))}
    </fieldset>
  )
}

/** The slider under the line: it takes the whole page back to a step. */
function Moment({
  end,
  moment,
  onMoment,
}: Pick<CurveProps, 'end' | 'moment' | 'onMoment'>) {
  return (
    <div className="moment">
      <input
        type="range"
        min={0}
        max={STOPS}
        value={end > 0 ? Math.round(((moment ?? end) / end) * STOPS) : STOPS}
        aria-label="Momento del entrenamiento"
        aria-valuetext={moment === null ? 'ahora' : `paso ${whole(moment)}`}
        onChange={({ target }) => {
          const stop = Number(target.value)
          onMoment(
            stop === STOPS
              ? null
              : Math.max(1, Math.round((stop / STOPS) * end)),
          )
        }}
      />
      <p>
        {moment === null ? (
          'Mové el punto para volver atrás: el orbe vuelve con vos.'
        ) : (
          <button type="button" className="link" onClick={() => onMoment(null)}>
            Volver al último paso
          </button>
        )}
      </p>
    </div>
  )
}

export function CurveScene(props: CurveProps) {
  const { metrics, end, moment, onMoment, level } = props
  const [field, setField] = useState<Field>('loss')
  const [hover, setHover] = useState<number | null>(null)
  const { label, format, logarithmic, validated } = FIELDS[field]

  const step = moment ?? end
  const reading = Math.min(end, Math.round(hover ?? step))
  const train = curve(metrics, field, DRAWN)
  const val = validated
    ? metrics
        .filter(({ split }) => split === 'val')
        .map((m): [number, number] => [m.step, m[field]])
    : []
  const measured = until(metrics, reading).findLast((m) => m.split === 'val')
  const trained = train.findLast(([at]) => at <= reading) ?? train[0]
  const stretch = train.length > 1 ? train[1]![0] - train[0]![0] : 1

  return (
    <section id="curva" className="scene">
      <div className="stage curve">
        <h2 className="title">Curva</h2>
        <Reading
          field={field}
          step={reading}
          val={measured?.[field]}
          train={trained?.[1]}
          stretch={stretch}
        />
        <div className="graph">
          <FieldChoice field={field} onField={setField} />
          <Plot
            train={train}
            val={val}
            level={
              level && (field === 'loss' || field === 'ppl')
                ? { value: level[field], name: level.name }
                : null
            }
            label={label}
            format={format}
            logarithmic={logarithmic}
            step={step}
            onHover={setHover}
            onPick={(at) => onMoment(at >= end ? null : Math.round(at))}
          />
          <Moment end={end} moment={moment} onMoment={onMoment} />
        </div>
      </div>
    </section>
  )
}
