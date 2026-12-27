import {
  Button,
  Chip,
  EmptyState,
  Field,
  isTyping,
  SectionTransition,
  Tile,
} from '@wefaber/ui'
import {
  ArrowLeft,
  ArrowRight,
  Dices,
  Gauge,
  Play,
  RotateCcw,
  Target,
} from 'lucide-react'
import { domAnimation, LazyMotion } from 'motion/react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import type {
  Action,
  Inspect,
  LiveExample,
  LiveModel,
} from '../../shared/types'
import { Heatmap } from '../components/Heatmap'
import {
  argmax,
  decidedAt,
  draw,
  uniform,
  END_ID,
  sample,
  useInspect,
  visible,
  type Sampling,
} from '../lib/inside'
import { useLiveLists } from '../lib/live'
import { hrefInside } from '../lib/router'
import { ACTION_LABEL, ACTION_ORDER, modelBlurb, pct } from '../lib/liveText'

const STAGES = [
  { key: 'tokens', title: 'Tokens' },
  { key: 'embeddings', title: 'Embeddings' },
  { key: 'layers', title: 'Capas y atención' },
  { key: 'next', title: 'Próximo token' },
  { key: 'action', title: 'Acción del router' },
] as const

type Pick = { id: number; text: string; p: number }
/** A generated token; `pos` is its place in the generated run. */
type Generated = Pick & { pos: number }

export function InsidePage({ initial = '' }: { initial?: string }) {
  const { models, examples, error: listError } = useLiveLists()
  const { data, status, error, fromPrompt, fromIds } = useInspect()
  const [run, setRun] = useState<string | null>(null)
  const [prompt, setPrompt] = useState(initial)
  const [missing, setMissing] = useState(false)
  const [stage, setStage] = useState(0)
  const [sel, setSel] = useState<number | null>(null)
  const [generated, setGenerated] = useState<Generated[]>([])

  const model =
    run ??
    models?.find((m) => m.id === 'rules-ref-v1')?.id ??
    models?.[0]?.id ??
    null

  // A linked text (#/inside/<text>) runs once, as soon as there is a model.
  const autoRan = useRef(false)
  useEffect(() => {
    if (autoRan.current || !model || !initial.trim()) return
    autoRan.current = true
    void fromPrompt(model, initial.trim())
  }, [model, initial, fromPrompt])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key === 'ArrowRight') setStage((s) => Math.min(s + 1, 4))
      if (e.key === 'ArrowLeft') setStage((s) => Math.max(s - 1, 0))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const look = (text = prompt) => {
    if (!text.trim() || !model) {
      setMissing(true)
      return
    }
    setMissing(false)
    history.replaceState(null, '', hrefInside(text.trim()))
    setGenerated([])
    setSel(null)
    void fromPrompt(model, text.trim())
  }

  const extend = (c: Pick) => {
    if (!data || !model) return
    setGenerated((g) => [...g, { ...c, pos: g.length }])
    setSel(null)
    void fromIds(model, [...data.tokens.map((t) => t.id), c.id])
  }

  const restart = () => {
    if (!data || !model || generated.length === 0) return
    const base = data.tokens
      .slice(0, data.tokens.length - generated.length)
      .map((t) => t.id)
    setGenerated([])
    setSel(null)
    void fromIds(model, base)
  }

  const selected = data ? (sel ?? data.tokens.length - 1) : 0

  return (
    <LazyMotion features={domAnimation}>
      <div className="flex flex-col gap-(--gutter)">
        <Tile title="El modelo por dentro">
          <p className="mb-4 max-w-3xl text-body text-muted">
            Una pasada real del modelo sobre tu texto, en tu GPU: cómo lo corta
            en tokens, qué vectores le asigna, a qué mira cada capa y qué
            probabilidades le da al próximo token. Nada de lo que ves acá es
            simulado.
          </p>
          <PromptPanel
            models={models}
            examples={examples}
            listError={listError}
            model={model}
            onModel={setRun}
            prompt={prompt}
            onPrompt={setPrompt}
            missing={missing}
            onLook={look}
          />
        </Tile>

        <nav
          aria-label="Etapas"
          className="sticky top-14 z-(--layer-bar) -my-2 flex flex-wrap items-center gap-2 bg-bg/90 py-2 backdrop-blur"
        >
          {STAGES.map((s, i) => (
            <Chip
              key={s.key}
              role="tab"
              selected={i === stage}
              onClick={() => setStage(i)}
            >
              {`${i + 1}. ${s.title}`}
            </Chip>
          ))}
          <span className="ml-auto hidden text-meta whitespace-nowrap text-muted sm:inline">
            ← → para cambiar de etapa
          </span>
        </nav>

        <div aria-live="polite" className="sr-only">
          {status === 'loading' ? 'Calculando…' : ''}
        </div>
        {status === 'error' && (
          <p className="text-body text-danger" role="alert">
            No se pudo correr el modelo: {error}
          </p>
        )}
        {!data && status !== 'error' && (
          <EmptyState>
            {status === 'loading'
              ? 'Cargando el modelo en la GPU (la primera vez tarda unos segundos)…'
              : 'Escribí un texto o tocá un ejemplo. Después recorré las cinco etapas, en orden: es el camino que hace el texto adentro del modelo.'}
          </EmptyState>
        )}
        {data && (
          <div
            className={`transition-opacity duration-(--dur-panel) ${status === 'loading' ? 'opacity-60' : ''}`}
          >
            <SectionTransition id={STAGES[stage]!.key}>
              <StageView
                stage={stage}
                data={data}
                selected={selected}
                onSelect={setSel}
                generated={generated}
                busy={status === 'loading'}
                onExtend={extend}
                onRestart={restart}
              />
            </SectionTransition>
            <div className="mt-4 flex justify-between gap-2">
              <Button
                variant="ghost"
                disabled={stage === 0}
                onClick={() => setStage(stage - 1)}
              >
                <ArrowLeft size={16} aria-hidden />
                Anterior
              </Button>
              <span className="self-center text-meta whitespace-nowrap text-muted">
                {data.run} · {data.device} · {data.ms} ms
              </span>
              <Button
                variant="ghost"
                disabled={stage === 4}
                onClick={() => setStage(stage + 1)}
              >
                Siguiente
                <ArrowRight size={16} aria-hidden />
              </Button>
            </div>
          </div>
        )}
      </div>
    </LazyMotion>
  )
}

/* ---------- Model, text and examples ---------- */

function PromptPanel({
  models,
  examples,
  listError,
  model,
  onModel,
  prompt,
  onPrompt,
  missing,
  onLook,
}: {
  models: LiveModel[] | null
  examples: LiveExample[]
  listError: string | null
  model: string | null
  onModel: (id: string) => void
  prompt: string
  onPrompt: (text: string) => void
  missing: boolean
  onLook: (text?: string) => void
}) {
  if (listError)
    return (
      <EmptyState>
        No se pudo leer la lista de modelos ({listError}). ¿Está corriendo el
        servidor? Probá con{' '}
        <code className="font-mono whitespace-nowrap">bun run dev</code>.
      </EmptyState>
    )
  if (!models) return null
  if (models.length === 0)
    return (
      <EmptyState>
        No hay modelos para abrir. Hace falta un run con{' '}
        <code className="font-mono whitespace-nowrap">ckpt/best.pt</code> y{' '}
        <code className="font-mono whitespace-nowrap">calibration.json</code>.
      </EmptyState>
    )
  const groups = [...new Set(examples.map((e) => e.group))]
  const empty = missing && !prompt.trim()
  return (
    <div className="flex flex-col gap-4">
      <fieldset className="flex flex-col gap-2">
        <legend className="mb-2 text-meta text-muted">Modelo</legend>
        <div className="flex flex-wrap gap-2">
          {models.map((m) => (
            <Chip
              key={m.id}
              selected={m.id === model}
              title={modelBlurb(m.id)}
              onClick={() => onModel(m.id)}
            >
              {m.id}
            </Chip>
          ))}
        </div>
      </fieldset>
      <form
        className="flex flex-col gap-2"
        onSubmit={(e) => {
          e.preventDefault()
          onLook()
        }}
      >
        <label htmlFor="inside-prompt" className="text-meta text-muted">
          Texto
        </label>
        <div className="flex flex-wrap gap-2">
          <Field
            id="inside-prompt"
            value={prompt}
            maxLength={2000}
            invalid={empty}
            aria-describedby="inside-missing"
            placeholder="Aplicá la operación glomaglata a 30 y 59."
            onChange={(e) => onPrompt(e.target.value)}
            className="min-w-64 flex-1"
          />
          <Button type="submit" variant="primary" size="lg">
            <Play size={16} aria-hidden />
            Mirar por dentro
          </Button>
        </div>
        <p
          id="inside-missing"
          aria-live="polite"
          className="text-meta text-danger"
        >
          {empty ? 'Falta el texto.' : ''}
        </p>
      </form>
      {groups.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-meta text-muted">Ejemplos:</span>
          {groups.flatMap((g) =>
            examples
              .filter((e) => e.group === g)
              .slice(0, 2)
              .map((e) => (
                <Chip
                  key={e.prompt}
                  title={g}
                  onClick={() => {
                    onPrompt(e.prompt)
                    onLook(e.prompt)
                  }}
                >
                  {e.prompt}
                </Chip>
              )),
          )}
        </div>
      )}
    </div>
  )
}

/* ---------- The current stage ---------- */

function StageView({
  stage,
  data,
  selected,
  onSelect,
  generated,
  busy,
  onExtend,
  onRestart,
}: {
  stage: number
  data: Inspect
  selected: number
  onSelect: (i: number) => void
  generated: Generated[]
  busy: boolean
  onExtend: (c: Pick) => void
  onRestart: () => void
}) {
  switch (stage) {
    case 0:
      return <TokensStage data={data} selected={selected} onPick={onSelect} />
    case 1:
      return (
        <EmbeddingsStage data={data} selected={selected} onPick={onSelect} />
      )
    case 2:
      return <LayersStage data={data} />
    case 3:
      return (
        <NextStage
          data={data}
          generated={generated}
          busy={busy}
          onPick={onExtend}
          onRestart={onRestart}
        />
      )
    default:
      return <ActionStage data={data} />
  }
}

/* ---------- Layout of a stage: explanation left, model right ---------- */

function Stage({
  n,
  title,
  what,
  tune,
  children,
}: {
  n: number
  title: string
  what: ReactNode
  tune: ReactNode
  children: ReactNode
}) {
  return (
    <Tile
      title={
        <span>
          <span className="mr-2 font-mono text-meta text-muted">
            {`Etapa ${n} / 5`}
          </span>
          {title}
        </span>
      }
    >
      <div className="grid gap-6 lg:grid-cols-[minmax(260px,360px)_1fr]">
        <div className="flex flex-col gap-4 text-body text-pretty">
          <div className="flex flex-col gap-2">{what}</div>
          <div className="flex flex-col gap-2 rounded-card border border-accent bg-accent/8 p-3">
            <p className="flex items-center gap-2 text-meta font-medium text-accent">
              <Gauge size={14} aria-hidden />
              Para optimizar
            </p>
            <div className="flex flex-col gap-2 text-meta">{tune}</div>
          </div>
        </div>
        <div className="min-w-0">{children}</div>
      </div>
    </Tile>
  )
}

function Meter({
  label,
  value,
  max = 1,
  text,
  strong = false,
}: {
  label: string
  value: number
  max?: number
  text: string
  strong?: boolean
}) {
  const w = max > 0 ? Math.max((value / max) * 100, 0.5) : 0
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-2 text-meta">
        <span
          className={`truncate font-mono ${strong ? 'text-accent' : 'text-muted'}`}
        >
          {label}
        </span>
        <span className="font-mono whitespace-nowrap tabular-nums">{text}</span>
      </div>
      <meter
        className="sr-only"
        aria-label={label}
        min={0}
        max={max}
        value={value}
      />
      <div
        className="h-2 overflow-hidden rounded-control bg-text/8"
        aria-hidden
      >
        <div
          className={`h-full rounded-control transition-[width] duration-(--dur-layout) ${strong ? 'bg-accent' : 'bg-text/30'}`}
          style={{ width: `${Math.min(w, 100)}%` }}
        />
      </div>
    </div>
  )
}

function TokenChip({
  text,
  id,
  special,
  selected,
  onClick,
}: {
  text: string
  id: number
  special: boolean
  selected: boolean
  onClick: () => void
}) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onClick}
      className={`flex flex-col items-start rounded-control px-2 py-1 text-left transition-colors duration-(--dur-fast) ${selected ? 'bg-accent/12 ring-1 ring-accent' : special ? 'bg-text/8 ring-1 ring-border' : 'bg-text/8 hover:bg-text/12'}`}
    >
      <span className="font-mono text-body whitespace-pre">
        {visible(text)}
      </span>
      <span className="font-mono text-caption text-muted tabular-nums">
        {id}
      </span>
    </button>
  )
}

/* ---------- 1. Tokens ---------- */

function TokensStage({
  data,
  selected,
  onPick,
}: {
  data: Inspect
  selected: number
  onPick: (i: number) => void
}) {
  const n = data.tokens.length
  const chars = data.tokens.reduce((a, t) => a + t.text.length, 0)
  return (
    <Stage
      n={1}
      title="El texto se corta en tokens"
      what={
        <>
          <p>
            El modelo nunca ve letras. Un tokenizador (el de GPT-2) corta el
            texto en pedazos de un vocabulario de 50 257 piezas y cambia cada
            pedazo por su número. Cortex suma 6 piezas propias: las cuatro
            acciones,{' '}
            <code className="font-mono whitespace-nowrap">
              &lt;|result|&gt;
            </code>{' '}
            y <code className="font-mono whitespace-nowrap">&lt;|end|&gt;</code>
            .
          </p>
          <p className="text-muted">
            El punto (·) es un espacio: el espacio va pegado al principio de la
            palabra, por eso «·hola» y «hola» son tokens distintos.
          </p>
        </>
      }
      tune={
        <>
          <p>
            Cada token generado es una pasada completa por las {data.n_layer}{' '}
            capas, y todo el texto tiene que entrar en {data.context} tokens de
            contexto.
          </p>
          <p>
            Los números largos y los nombres inventados se parten en muchos
            tokens: copiarlos exige acertar varios seguidos. Por eso existe la
            restricción de copia.
          </p>
        </>
      }
    >
      <p className="mb-3 text-meta text-muted tabular-nums">
        {n} tokens · {chars} caracteres · {(chars / Math.max(n, 1)).toFixed(1)}{' '}
        caracteres por token · {pct(n / data.context)} del contexto
      </p>
      <div className="flex flex-wrap gap-1.5">
        {data.tokens
          .map((t, pos) => ({ ...t, pos }))
          .map((t) => (
            <TokenChip
              key={t.pos}
              text={t.text}
              id={t.id}
              special={t.special}
              selected={t.pos === selected}
              onClick={() => onPick(t.pos)}
            />
          ))}
      </div>
    </Stage>
  )
}

/* ---------- 2. Embeddings ---------- */

function EmbeddingsStage({
  data,
  selected,
  onPick,
}: {
  data: Inspect
  selected: number
  onPick: (i: number) => void
}) {
  const e = data.embeddings
  const k = selected - e.offset
  const tok = data.tokens[selected]
  const labels = data.tokens.slice(e.offset).map((t) => t.text)
  const vec = k >= 0 ? (e.vec[k] ?? []) : []
  const vmax = Math.max(...vec.map(Math.abs), 1e-6)
  return (
    <Stage
      n={2}
      title="Cada token se vuelve un vector"
      what={
        <>
          <p>
            Cada número elige una fila de una tabla de {e.dim} valores (la tabla
            de embeddings). A esa fila se le suma otra que dice en qué posición
            está el token. Ese vector es lo único que entra a las capas.
          </p>
          <p className="text-muted">
            Tocá un token de la matriz para ver su vector y sus vecinos: los
            tokens del vocabulario con el vector más parecido (coseno).
          </p>
        </>
      }
      tune={
        <>
          <p>
            Las filas de las acciones arrancaron todas iguales (el promedio del
            vocabulario). Si siguen muy parecidas entre sí, al router le cuesta
            separarlas: es una señal para entrenar más o darles más peso.
          </p>
          <p>
            La tabla es {data.tokens.length > 0 ? '50 304' : ''} × {e.dim}: casi
            40 M de los parámetros del modelo están acá.
          </p>
        </>
      }
    >
      <div className="grid gap-6 xl:grid-cols-[1fr_minmax(260px,340px)]">
        <div className="flex flex-col gap-2">
          <h3 className="text-meta text-muted">
            Parecido entre los tokens (coseno de sus filas)
          </h3>
          <Heatmap
            values={e.sim}
            rows={labels}
            cols={labels}
            signed
            highlight={k >= 0 ? k : undefined}
            onPick={(i) => onPick(i + e.offset)}
            label="Similitud coseno entre los embeddings de los tokens"
          />
        </div>
        {tok && k >= 0 && (
          <div className="flex flex-col gap-4">
            <div>
              <p className="font-mono text-h3 whitespace-pre">
                {visible(tok.text)}
              </p>
              <p className="text-meta text-muted tabular-nums">
                id {tok.id} · largo del vector {e.tok_norm[selected]} · de la
                posición {e.pos_norm[selected]}
              </p>
            </div>
            <div>
              <h3 className="mb-1 text-meta text-muted">
                Primeros {vec.length} de {e.dim} valores
              </h3>
              <svg
                viewBox={`0 0 ${vec.length * 6} 60`}
                className="h-16 w-full"
                preserveAspectRatio="none"
                role="img"
                aria-label={`Primeros ${vec.length} valores del vector`}
              >
                <line
                  x1={0}
                  x2={vec.length * 6}
                  y1={30}
                  y2={30}
                  stroke="var(--border)"
                />
                {vec.map((v, i) => {
                  const hgt = (Math.abs(v) / vmax) * 28
                  return (
                    <rect
                      key={i}
                      x={i * 6}
                      y={v >= 0 ? 30 - hgt : 30}
                      width={5}
                      height={Math.max(hgt, 0.5)}
                      fill={v >= 0 ? 'var(--accent)' : 'var(--danger)'}
                    />
                  )
                })}
              </svg>
            </div>
            <div className="flex flex-col gap-2">
              <h3 className="text-meta text-muted">
                Vecinos en el vocabulario
              </h3>
              {(e.neighbors[k] ?? []).map((nb) => (
                <Meter
                  key={nb.id}
                  label={visible(nb.text)}
                  value={Math.max(nb.cos, 0)}
                  text={nb.cos.toFixed(2)}
                />
              ))}
            </div>
          </div>
        )}
      </div>
    </Stage>
  )
}

/* ---------- 3. Layers and attention ---------- */

function LayersStage({ data }: { data: Inspect }) {
  const [layer, setLayer] = useState(data.n_layer - 1)
  const [head, setHead] = useState<number | 'mean'>('mean')
  const L = data.layers[Math.min(layer, data.layers.length - 1)]!
  const labels = data.tokens.slice(data.attn_offset).map((t) => t.text)
  const final = argmax(data.route.probs)
  const from = decidedAt(data.layers, final)
  const maxNorm = Math.max(
    ...data.layers.flatMap((l) => [l.attn_norm, l.mlp_norm]),
  )
  const heads = L.attn_heads_last
  const lastRow =
    head === 'mean'
      ? (L.attn_mean.at(-1) ?? [])
      : (heads[head] ?? []).slice(data.attn_offset)
  const ranked = lastRow
    .map((v, i) => ({ v, t: labels[i] ?? '', i }))
    .sort((a, b) => b.v - a.v)
    .slice(0, 6)

  return (
    <Stage
      n={3}
      title="Las capas leen el contexto"
      what={
        <>
          <p>
            El vector pasa por {data.n_layer} capas iguales. En cada una,{' '}
            {data.n_head} cabezas de atención deciden a qué tokens anteriores
            mirar (nunca a los de adelante) y mezclan lo que ven; después un MLP
            transforma el resultado. Todo se suma a un mismo vector, el residuo.
          </p>
          <p className="text-muted">
            La lente de logits aplica la salida del modelo al residuo de cada
            capa: muestra qué diría el modelo si lo cortáramos ahí.
          </p>
        </>
      }
      tune={
        <>
          {from !== null && from < data.n_layer - 1 ? (
            <p>
              La acción final (
              <span className="font-medium">{ACTION_LABEL[final]}</span>) ya
              gana desde la capa {from + 1} de {data.n_layer}. Para elegir la
              acción alcanzaría con {from + 1} capas: es candidata a salida
              temprana en el primer token.
            </p>
          ) : (
            <p>
              La acción recién se define en las últimas capas: acá no hay margen
              para cortar antes.
            </p>
          )}
          <p>
            Las capas donde atención y MLP casi no suman al residuo son las
            primeras candidatas para podar o compartir pesos.
          </p>
        </>
      }
    >
      <div className="flex flex-col gap-6">
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <label htmlFor="inside-layer" className="text-meta text-muted">
              Capa
            </label>
            <input
              id="inside-layer"
              type="range"
              min={0}
              max={data.n_layer - 1}
              value={layer}
              onChange={(e) => setLayer(Number(e.target.value))}
              className="w-48 accent-(--accent)"
            />
            <span className="font-mono text-body tabular-nums">
              {layer + 1} / {data.n_layer}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-meta text-muted">Cabeza</span>
            <Chip selected={head === 'mean'} onClick={() => setHead('mean')}>
              promedio
            </Chip>
            {heads.map((_, h) => (
              <Chip key={h} selected={head === h} onClick={() => setHead(h)}>
                {h + 1}
              </Chip>
            ))}
          </div>
        </div>

        <div className="grid gap-6 xl:grid-cols-[1fr_minmax(260px,340px)]">
          <div className="flex flex-col gap-2">
            <h3 className="text-meta text-muted">
              {head === 'mean'
                ? `Atención de la capa ${layer + 1}, promedio de las ${data.n_head} cabezas (fila: quién mira · columna: a quién)`
                : `Cabeza ${head + 1}: a qué mira el último token`}
            </h3>
            {head === 'mean' ? (
              <Heatmap
                values={L.attn_mean}
                rows={labels}
                cols={labels}
                highlight={labels.length - 1}
                label={`Matriz de atención de la capa ${layer + 1}`}
              />
            ) : (
              <Heatmap
                values={[lastRow]}
                rows={[labels.at(-1) ?? '']}
                cols={labels}
                label={`Atención de la cabeza ${head + 1} desde el último token`}
              />
            )}
          </div>
          <div className="flex flex-col gap-2">
            <h3 className="text-meta text-muted">
              Lo que más mira el último token
            </h3>
            {ranked.map((r) => (
              <Meter
                key={r.i}
                label={visible(r.t)}
                value={r.v}
                text={pct(r.v)}
              />
            ))}
          </div>
        </div>

        <div className="flex flex-col gap-2">
          <h3 className="text-meta text-muted">
            Capa por capa, en el último token
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-meta">
              <thead>
                <tr className="text-left text-muted">
                  <th className="py-1 pr-3 font-normal">Capa</th>
                  <th className="py-1 pr-3 font-normal">
                    Token que predice (lente)
                  </th>
                  <th className="w-1/4 py-1 pr-3 font-normal">
                    {`P(${ACTION_LABEL[final].toLowerCase()})`}
                  </th>
                  <th className="w-1/5 py-1 pr-3 font-normal">
                    Suma la atención
                  </th>
                  <th className="w-1/5 py-1 font-normal">Suma el MLP</th>
                </tr>
              </thead>
              <tbody>
                {data.layers
                  .map((l, n) => ({ l, n }))
                  .map(({ l, n: i }) => {
                    const top = l.lens_top[0]
                    const settled = from !== null && i >= from
                    return (
                      <tr
                        key={i}
                        aria-current={i === layer ? 'true' : undefined}
                        className={`border-t border-border ${i === layer ? 'bg-accent/8' : 'hover:bg-text/4'}`}
                      >
                        <td className="py-1.5 pr-3">
                          <button
                            type="button"
                            aria-label={`Ver la capa ${i + 1}`}
                            aria-pressed={i === layer}
                            onClick={() => setLayer(i)}
                            className="rounded-control px-1.5 font-mono tabular-nums hover:bg-text/8"
                          >
                            {i + 1}
                          </button>
                        </td>
                        <td className="py-1.5 pr-3 font-mono whitespace-pre">
                          {top ? `${visible(top.text)}  ${pct(top.p)}` : ''}
                        </td>
                        <td className="py-1.5 pr-3">
                          <Meter
                            label={argmax(l.lens_actions)}
                            value={l.lens_actions[final]}
                            text={pct(l.lens_actions[final])}
                            strong={settled}
                          />
                        </td>
                        <td className="py-1.5 pr-3">
                          <Meter
                            label="atención"
                            value={l.attn_norm}
                            max={maxNorm}
                            text={l.attn_norm.toFixed(1)}
                          />
                        </td>
                        <td className="py-1.5">
                          <Meter
                            label="MLP"
                            value={l.mlp_norm}
                            max={maxNorm}
                            text={l.mlp_norm.toFixed(1)}
                          />
                        </td>
                      </tr>
                    )
                  })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </Stage>
  )
}

/* ---------- 4. Next token ---------- */

function NextStage({
  data,
  generated,
  busy,
  onPick,
  onRestart,
}: {
  data: Inspect
  generated: Generated[]
  busy: boolean
  onPick: (c: Pick) => void
  onRestart: () => void
}) {
  const [s, setS] = useState<Sampling>({ temperature: 1, topK: 40, topP: 1 })
  const cands = sample(data.next.top, s)
  const covered = data.next.top.reduce((a, c) => a + c.p, 0)
  const greedy = data.next.top[0]
  const ended = generated.at(-1)?.id === END_ID
  const shown = cands.slice(0, 20)
  const maxP = Math.max(...cands.map((c) => c.pFinal), 1e-6)

  const roll = () => {
    const c = draw(cands, uniform())
    if (c) onPick({ id: c.id, text: c.text, p: c.pFinal })
  }

  return (
    <Stage
      n={4}
      title="Se elige el próximo token"
      what={
        <>
          <p>
            La última capa da un puntaje (logit) a cada uno de los 50 304
            tokens. Softmax los convierte en probabilidades. Después se elige
            uno, se agrega al texto y todo vuelve a empezar: así se genera,
            token por token.
          </p>
          <p className="text-muted">
            Se muestran los {data.next.top.length} más probables: juntos suman{' '}
            {pct(covered)} de la probabilidad. Temperatura, top-k y top-p se
            recalculan sobre ellos, en el navegador, con los logits reales.
          </p>
        </>
      }
      tune={
        <>
          <p>
            Cortex genera en modo codicioso: siempre el más probable. Es
            determinístico, que es lo que querés para scripts y nombres.
          </p>
          <p>
            Incertidumbre (entropía) en este paso:{' '}
            <span className="font-mono tabular-nums">
              {data.next.entropy.toFixed(2)} nats
            </span>
            . Alta en un dato que debería copiarse = el modelo no lo tiene
            claro; ahí ayudan las restricciones de copia.
          </p>
        </>
      }
    >
      <div className="flex flex-col gap-5">
        <div className="grid gap-4 sm:grid-cols-3">
          <Slider
            id="s-temp"
            label="Temperatura"
            value={s.temperature}
            min={0.1}
            max={2}
            step={0.05}
            text={s.temperature.toFixed(2)}
            onChange={(v) => setS({ ...s, temperature: v })}
          />
          <Slider
            id="s-topk"
            label="Top-k"
            value={s.topK}
            min={1}
            max={data.next.top.length}
            step={1}
            text={String(s.topK)}
            onChange={(v) => setS({ ...s, topK: v })}
          />
          <Slider
            id="s-topp"
            label="Top-p"
            value={s.topP}
            min={0.05}
            max={1}
            step={0.01}
            text={s.topP.toFixed(2)}
            onChange={(v) => setS({ ...s, topP: v })}
          />
        </div>

        <div className="flex flex-wrap gap-2">
          <Button
            variant="primary"
            disabled={busy || ended || !greedy}
            onClick={() =>
              greedy &&
              onPick({ id: greedy.id, text: greedy.text, p: greedy.p })
            }
          >
            <Target size={16} aria-hidden />
            Elegir el más probable
          </Button>
          <Button disabled={busy || ended} onClick={roll}>
            <Dices size={16} aria-hidden />
            Sortear con estos ajustes
          </Button>
          <Button
            variant="ghost"
            disabled={busy || generated.length === 0}
            onClick={onRestart}
          >
            <RotateCcw size={16} aria-hidden />
            Volver al texto original
          </Button>
        </div>

        {generated.length > 0 && (
          <div className="flex flex-col gap-2">
            <h3 className="text-meta text-muted">
              Generado ({generated.length}{' '}
              {generated.length === 1 ? 'token' : 'tokens'})
              {ended && ' · el modelo cerró con <|end|>'}
            </h3>
            <div className="flex flex-wrap gap-1.5">
              {generated.map((g) => (
                <span
                  key={g.pos}
                  title={`probabilidad ${pct(g.p)}`}
                  className="rounded-control bg-accent/12 px-2 py-1 font-mono text-body whitespace-pre"
                >
                  {visible(g.text)}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="grid gap-x-6 gap-y-2 sm:grid-cols-2">
          {shown.map((c, i) => (
            <div key={c.id} className={c.kept ? '' : 'opacity-40'}>
              <Meter
                label={`${i + 1}. ${visible(c.text)}`}
                value={c.pFinal}
                max={maxP}
                strong={i === 0}
                text={
                  c.kept
                    ? `${pct(c.pFinal)} (modelo ${pct(c.p)})`
                    : `fuera (modelo ${pct(c.p)})`
                }
              />
            </div>
          ))}
        </div>
      </div>
    </Stage>
  )
}

function Slider({
  id,
  label,
  value,
  min,
  max,
  step,
  text,
  onChange,
}: {
  id: string
  label: string
  value: number
  min: number
  max: number
  step: number
  text: string
  onChange: (v: number) => void
}) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between">
        <label htmlFor={id} className="text-meta text-muted">
          {label}
        </label>
        <span className="font-mono text-meta tabular-nums">{text}</span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-(--accent)"
      />
    </div>
  )
}

/* ---------- 5. Action ---------- */

function ActionStage({ data }: { data: Inspect }) {
  const final: Action = argmax(data.route.probs)
  const T = data.route.temperature
  return (
    <Stage
      n={5}
      title="El primer token es la acción"
      what={
        <>
          <p>
            Después de la pregunta, el router no mira los 50 304 tokens: solo
            los cuatro de acción. Divide sus logits por la temperatura calibrada
            (T = {T.toFixed(2)}) y elige el mayor. Esa probabilidad es la
            confianza que ves en «En vivo».
          </p>
          <p className="text-muted">
            Si generaste tokens en la etapa 4, esto se calcula sobre el texto
            más lo generado: el router en serio solo decide en el primer token.
          </p>
        </>
      }
      tune={
        <>
          <p>
            La temperatura no cambia cuál acción gana, cambia cuánta confianza
            reporta. Calibrada, un 80 % acierta cerca de 8 de cada 10 veces: eso
            permite poner un umbral (por ejemplo, abstenerse debajo de 50 %) sin
            reentrenar.
          </p>
          <p>La etapa 3 muestra en qué capa ya está decidida la acción.</p>
        </>
      }
    >
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="flex flex-col gap-3">
          <h3 className="text-meta text-muted">
            Probabilidad de cada acción (T = {T.toFixed(2)})
          </h3>
          {ACTION_ORDER.map((a) => (
            <Meter
              key={a}
              label={ACTION_LABEL[a]}
              value={data.route.probs[a]}
              text={pct(data.route.probs[a])}
              strong={a === final}
            />
          ))}
        </div>
        <div className="flex flex-col gap-3">
          <h3 className="text-meta text-muted">Logits crudos (antes de T)</h3>
          <table className="text-meta">
            <tbody>
              {ACTION_ORDER.map((a) => (
                <tr key={a} className="border-t border-border">
                  <td className="py-1.5 pr-3 font-mono whitespace-nowrap">
                    {`<|${a}|>`}
                  </td>
                  <td className="py-1.5 font-mono tabular-nums">
                    {data.route.raw_logits[a].toFixed(2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-meta text-muted">
            Para ver el ciclo completo (buscar, escribir el script, ejecutarlo y
            responder), abrí{' '}
            <a href="#/live" className="text-accent underline">
              En vivo
            </a>{' '}
            con el mismo texto.
          </p>
        </div>
      </div>
    </Stage>
  )
}
