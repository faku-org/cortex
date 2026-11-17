import {
  Button,
  Chip,
  Dock,
  EmptyState,
  Field,
  IconButton,
  Tile,
} from '@wefaber/ui'
import { Info, Play, X } from 'lucide-react'
import { domAnimation, LazyMotion } from 'motion/react'
import { useEffect, useState } from 'react'
import { LiveDiagram } from '../components/LiveDiagram'
import { type Speed, type Step, useLiveLists, useLiveRun } from '../lib/live'
import { EXPLAIN, modelBlurb, summarize } from '../lib/liveText'

type Explained = Step['kind'] | 'cot'

export function LivePage() {
  const { models, examples, error: listError } = useLiveLists()
  const [run, setRun] = useState<string | null>(null)
  const [copyCheck, setCopyCheck] = useState(true)
  const [speed, setSpeed] = useState<Speed>('lenta')
  const [prompt, setPrompt] = useState('')
  /** Expected answer of the chosen example; `undefined` for a free question. */
  const [expected, setExpected] = useState<string | null | undefined>(undefined)
  const [missing, setMissing] = useState(false)
  const [explain, setExplain] = useState<Explained | null>(null)
  const { trace, status, ask } = useLiveRun(speed)

  const model =
    run ??
    models?.find((m) => m.id === 'rules-ref-v1')?.id ??
    models?.[0]?.id ??
    null

  useEffect(() => {
    if (!explain) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setExplain(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [explain])

  const submit = (text = prompt, exp = expected) => {
    if (!text.trim() || !model) {
      setMissing(true)
      return
    }
    setMissing(false)
    setExpected(exp)
    ask(model, text.trim(), copyCheck)
  }

  const groups = [...new Set(examples.map((e) => e.group))]
  const running = status === 'running'
  const summary = status === 'done' ? summarize(trace) : ''
  const info = explain ? EXPLAIN[explain] : null

  return (
    <LazyMotion features={domAnimation}>
      <div className="flex flex-col gap-(--gutter)">
        <Tile
          title="Ver al modelo trabajar"
          actions={
            <Button variant="ghost" onClick={() => setExplain('cot')}>
              <Info size={16} aria-hidden />
              ¿Dónde está el razonamiento?
            </Button>
          }
        >
          {listError && (
            <EmptyState>
              No se pudo leer la lista de modelos ({listError}). ¿Está corriendo
              el servidor? Probá con{' '}
              <code className="font-mono whitespace-nowrap">bun run dev</code>.
            </EmptyState>
          )}
          {models && models.length === 0 && (
            <EmptyState>
              No hay modelos para correr. Hace falta un run con{' '}
              <code className="font-mono whitespace-nowrap">ckpt/best.pt</code>{' '}
              y{' '}
              <code className="font-mono whitespace-nowrap">
                calibration.json
              </code>
              .
            </EmptyState>
          )}
          {models && models.length > 0 && (
            <div className="flex flex-col gap-5">
              <section
                aria-labelledby="live-model"
                className="flex flex-col gap-2"
              >
                <h3 id="live-model" className="text-meta text-muted">
                  Modelo
                </h3>
                <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                  {models.map((m) => {
                    const selected = m.id === model
                    return (
                      <button
                        key={m.id}
                        type="button"
                        aria-pressed={selected}
                        onClick={() => setRun(m.id)}
                        className={`flex flex-col gap-1 rounded-card px-4 py-3 text-left transition-colors duration-(--dur-fast) ${selected ? 'bg-accent/10 text-text ring-1 ring-accent' : 'bg-surface-2 hover:bg-text/8'}`}
                      >
                        <span
                          className={`font-mono text-body whitespace-nowrap ${selected ? 'text-accent' : ''}`}
                        >
                          {m.id}
                        </span>
                        <span className="text-meta text-muted">
                          {modelBlurb(m.id)}
                        </span>
                      </button>
                    )
                  })}
                </div>
              </section>

              <div className="flex flex-wrap gap-x-8 gap-y-3">
                <fieldset className="flex flex-col gap-2">
                  <legend className="mb-2 text-meta text-muted">
                    Revisiones (sin reentrenar)
                  </legend>
                  <div className="flex gap-2">
                    <Chip
                      selected={copyCheck}
                      onClick={() => setCopyCheck(true)}
                    >
                      prendidas
                    </Chip>
                    <Chip
                      selected={!copyCheck}
                      onClick={() => setCopyCheck(false)}
                    >
                      apagadas
                    </Chip>
                  </div>
                  <p className="max-w-md text-meta text-muted">
                    Prendidas: solo puede copiar números y palabras de la
                    pregunta o de lo que encontró, y si la búsqueda no nombra lo
                    que pidió, se frena.
                  </p>
                </fieldset>
                <fieldset className="flex flex-col gap-2">
                  <legend className="mb-2 text-meta text-muted">
                    Velocidad
                  </legend>
                  <div className="flex gap-2">
                    <Chip
                      selected={speed === 'lenta'}
                      onClick={() => setSpeed('lenta')}
                    >
                      paso a paso
                    </Chip>
                    <Chip
                      selected={speed === 'real'}
                      onClick={() => setSpeed('real')}
                    >
                      tiempo real
                    </Chip>
                  </div>
                  <p className="max-w-md text-meta text-muted">
                    En tiempo real todo pasa en un segundo. Paso a paso frena en
                    cada decisión para que se pueda leer.
                  </p>
                </fieldset>
              </div>

              <form
                className="flex flex-col gap-2"
                onSubmit={(e) => {
                  e.preventDefault()
                  submit()
                }}
              >
                <label htmlFor="live-prompt" className="text-meta text-muted">
                  Pregunta
                </label>
                <div className="flex flex-wrap gap-2">
                  <Field
                    id="live-prompt"
                    value={prompt}
                    maxLength={500}
                    invalid={missing && !prompt.trim()}
                    aria-describedby="live-missing"
                    placeholder="Aplicá la operación glomaglata a 30 y 59."
                    onChange={(e) => {
                      setPrompt(e.target.value)
                      setExpected(undefined)
                    }}
                    className="min-w-64 flex-1"
                  />
                  <Button type="submit" variant="primary" size="lg">
                    <Play size={16} aria-hidden />
                    Preguntar
                  </Button>
                </div>
                <p
                  id="live-missing"
                  aria-live="polite"
                  className="text-meta text-danger"
                >
                  {missing && !prompt.trim() ? 'Falta la pregunta.' : ''}
                </p>
              </form>

              <section
                aria-labelledby="live-examples"
                className="flex flex-col gap-3"
              >
                <h3 id="live-examples" className="text-meta text-muted">
                  Ejemplos del experimento (tocá uno para preguntarlo)
                </h3>
                {groups.map((g) => (
                  <div key={g} className="flex flex-wrap items-center gap-2">
                    <span className="w-56 text-meta">{g}</span>
                    {examples
                      .filter((e) => e.group === g)
                      .map((e) => (
                        <Chip
                          key={e.prompt}
                          onClick={() => {
                            setPrompt(e.prompt)
                            submit(e.prompt, e.expected)
                          }}
                        >
                          {e.prompt}
                        </Chip>
                      ))}
                  </div>
                ))}
              </section>
            </div>
          )}
        </Tile>

        <Tile
          title="Lo que hizo"
          actions={
            trace.run && (
              <span className="text-meta whitespace-nowrap text-muted">
                {trace.run} · grafo {trace.graph} · {trace.device}
                {trace.seconds !== null && ` · ${trace.seconds} s`}
              </span>
            )
          }
        >
          {status === 'idle' && (
            <EmptyState>
              Hacé una pregunta o tocá un ejemplo. Vas a ver cada paso: qué
              decide, qué busca, qué script escribe y qué le devuelven las
              herramientas.
            </EmptyState>
          )}
          {trace.loading && (
            <p className="mb-3 text-meta text-muted" aria-live="polite">
              Cargando el modelo en la GPU (la primera vez tarda unos segundos)…
            </p>
          )}
          {trace.steps.length > 0 && (
            <LiveDiagram
              steps={trace.steps}
              running={running}
              expected={expected}
              onExplain={setExplain}
            />
          )}
          {trace.error && (
            <p className="mt-3 text-body text-danger" role="alert">
              No se pudo correr: {trace.error}
            </p>
          )}
          <p aria-live="polite" className="mt-4 max-w-3xl text-body-lg">
            {summary}
          </p>
        </Tile>
      </div>

      <Dock open={info !== null} width={420}>
        {info && (
          <div className="flex h-full flex-col gap-3 overflow-y-auto rounded-panel border border-border bg-surface p-tile shadow-lg">
            <div className="flex items-start justify-between gap-2">
              <h2 className="text-h3 font-medium">{info.title}</h2>
              <IconButton
                label="Cerrar"
                icon={<X size={16} aria-hidden />}
                onClick={() => setExplain(null)}
              />
            </div>
            {info.body.map((p) => (
              <p key={p} className="text-body text-muted">
                {p}
              </p>
            ))}
          </div>
        )}
      </Dock>
    </LazyMotion>
  )
}
