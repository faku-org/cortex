import {
  ArrowRight,
  Ban,
  CircleCheck,
  CircleX,
  Code,
  Flag,
  GitBranch,
  Info,
  MessageSquare,
  MessageSquareText,
  Search,
  ShieldCheck,
  Split,
} from 'lucide-react'
import { m, useReducedMotion } from 'motion/react'
import type { ReactNode } from 'react'
import type { Step } from '../lib/live'
import { ACTION_LABEL, ACTION_ORDER, pct, resultText } from '../lib/liveText'

type Kind = Step['kind']

const ICON: Record<Kind, ReactNode> = {
  question: <MessageSquare size={16} aria-hidden />,
  decide: <Split size={16} aria-hidden />,
  search: <Search size={16} aria-hidden />,
  next: <GitBranch size={16} aria-hidden />,
  execute: <Code size={16} aria-hidden />,
  answer: <MessageSquareText size={16} aria-hidden />,
  outcome: <Flag size={16} aria-hidden />,
}

const TITLE: Record<Kind, string> = {
  question: 'Pregunta',
  decide: 'Decide qué hacer',
  search: 'Busca en el grafo',
  next: '¿Sigue o responde?',
  execute: 'Escribe un script',
  answer: 'Responde',
  outcome: 'Resultado',
}

const LEAD: Record<Kind, string> = {
  question: 'Lo que le preguntaste.',
  decide: 'Elige una de cuatro acciones antes de escribir nada.',
  search: 'Escribe qué buscar; un buscador trae las 3 tarjetas más parecidas.',
  next: 'Con el resultado a la vista, ¿calcula algo o ya responde?',
  execute:
    'No hace la cuenta en la cabeza: la escribe y la computadora la corre.',
  answer: 'Escribe la respuesta final.',
  outcome: 'Cómo terminó.',
}

/** Status is icon + colour + text, never colour alone. */
function Status({ ok, children }: { ok: boolean; children: ReactNode }) {
  return (
    <span
      className={`inline-flex items-center gap-1 text-meta ${ok ? 'text-success' : 'text-danger'}`}
    >
      {ok ? (
        <CircleCheck size={14} aria-hidden />
      ) : (
        <CircleX size={14} aria-hidden />
      )}
      {children}
    </span>
  )
}

function Tag({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-control bg-text/8 px-2 py-0.5 text-meta whitespace-nowrap text-muted">
      <ShieldCheck size={12} aria-hidden />
      {children}
    </span>
  )
}

function Bar({
  label,
  p,
  chosen,
}: {
  label: string
  p: number
  chosen: boolean
}) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-2 text-meta">
        <span
          className={`inline-flex items-center gap-1 ${chosen ? 'font-medium text-accent' : 'text-muted'}`}
        >
          {chosen && <CircleCheck size={12} aria-hidden />}
          {label}
        </span>
        <span className="font-mono whitespace-nowrap">{pct(p)}</span>
      </div>
      <div
        className="h-2 overflow-hidden rounded-control bg-text/8"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(p * 100)}
      >
        <div
          className={`h-full rounded-control transition-[width] duration-(--dur-layout) ${chosen ? 'bg-accent' : 'bg-text/30'}`}
          style={{ width: `${Math.max(p * 100, 1)}%` }}
        />
      </div>
    </div>
  )
}

const Caret = () => (
  <span aria-hidden className="text-accent">
    ▍
  </span>
)

function Body({
  step,
  active,
  expected,
}: {
  step: Step
  active: boolean
  expected: string | null | undefined
}) {
  switch (step.kind) {
    case 'question':
      return <p className="text-body-lg">{step.prompt}</p>
    case 'decide':
      return (
        <div className="flex flex-col gap-2">
          {ACTION_ORDER.map((a) => (
            <Bar
              key={a}
              label={ACTION_LABEL[a]}
              p={step.probs[a]}
              chosen={a === step.action}
            />
          ))}
        </div>
      )
    case 'next':
      return (
        <div className="flex flex-col gap-2">
          <Bar
            label="Calcular con un script"
            p={step.pExecute}
            chosen={step.choice === 'execute'}
          />
          <Bar
            label="Responder ya"
            p={step.pAnswer}
            chosen={step.choice === 'answer'}
          />
        </div>
      )
    case 'search':
      return (
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap gap-1">
            {step.copy && <Tag>solo palabras de la pregunta</Tag>}
          </div>
          <p className="font-mono text-body">
            «{step.query}
            {active && !step.cards && <Caret />}»
          </p>
          {step.cards && step.cards.length === 0 && (
            <p className="text-meta text-muted">No volvió ninguna tarjeta.</p>
          )}
          {step.cards && step.cards.length > 0 && (
            <ol className="flex flex-col gap-1.5">
              {step.cards.map((c, i) => (
                <li key={c.id} className="text-meta">
                  <div className="flex items-baseline justify-between gap-2">
                    <span
                      className={`truncate font-mono ${i === 0 ? 'text-text' : 'text-muted'}`}
                    >
                      {c.id}
                    </span>
                    <span className="font-mono whitespace-nowrap text-muted">
                      {c.score.toFixed(1)} pts
                    </span>
                  </div>
                  {i === 0 && (
                    <p className="mt-0.5 line-clamp-3 text-muted">
                      {c.content}
                    </p>
                  )}
                </li>
              ))}
            </ol>
          )}
          {step.cards && step.check && (
            <Status ok={!step.notFound}>
              {step.notFound
                ? 'Ninguna tarjeta nombra lo que buscó: se frena'
                : 'La primera tarjeta nombra lo que buscó'}
            </Status>
          )}
        </div>
      )
    case 'execute':
      return (
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap gap-1">
            {step.copy && <Tag>solo números de la pregunta o tarjetas</Tag>}
          </div>
          <pre className="overflow-x-auto rounded-control bg-surface px-3 py-2 font-mono text-meta whitespace-pre-wrap">
            {step.code}
            {active && step.valid === null && <Caret />}
          </pre>
          {step.valid === false && (
            <Status ok={false}>Script inválido: no se corre</Status>
          )}
          {step.ran && (
            <Status ok={step.ran.ok}>
              {step.ran.ok
                ? `Lo corrió y dio ${resultText(step.ran.result)}`
                : `Falló al correr: ${step.ran.error ?? ''}`}
            </Status>
          )}
        </div>
      )
    case 'answer':
      return (
        <p className="font-mono text-h3">
          {step.text}
          {active && <Caret />}
        </p>
      )
    case 'outcome': {
      const abstained = step.action === 'abstain'
      const head = abstained ? (
        <span className="inline-flex items-center gap-1 text-body-lg">
          <Ban size={16} aria-hidden /> Dijo que no sabe
        </span>
      ) : (
        <span className="text-body-lg">
          Respondió <span className="font-mono">{step.final ?? '—'}</span>
        </span>
      )
      const why = step.notFound
        ? 'La búsqueda no encontró la regla.'
        : step.invalidScript
          ? 'El script no era válido.'
          : null
      return (
        <div className="flex flex-col gap-2">
          {head}
          {why && <p className="text-meta text-muted">{why}</p>}
          {expected !== undefined && (
            <Verdict expected={expected} step={step} />
          )}
        </div>
      )
    }
  }
}

function Verdict({
  expected,
  step,
}: {
  expected: string | null
  step: Extract<Step, { kind: 'outcome' }>
}) {
  if (expected === null)
    return step.action === 'abstain' ? (
      <Status ok>Bien: esa regla no existe</Status>
    ) : (
      <Status ok={false}>Inventó: esa regla no existe</Status>
    )
  const ok = step.action !== 'abstain' && (step.final ?? '').trim() === expected
  return (
    <Status ok={ok}>
      {ok
        ? `Coincide con lo esperado (${expected})`
        : `Lo esperado era ${expected}`}
    </Status>
  )
}

/**
 * The run as a left-to-right chain of steps (X first; it wraps on narrow
 * screens). Each step fades in as its event arrives.
 */
export function LiveDiagram({
  steps,
  running,
  expected,
  onExplain,
}: {
  steps: Step[]
  running: boolean
  /** `undefined`: free question, nothing to compare against. */
  expected: string | null | undefined
  onExplain: (kind: Kind) => void
}) {
  const reduce = useReducedMotion()
  return (
    <ol className="flex flex-wrap items-stretch gap-x-2 gap-y-4">
      {steps.map((s, i) => {
        const active = running && i === steps.length - 1
        return (
          <li key={i} className="flex items-center gap-2">
            {i > 0 && (
              <ArrowRight
                size={18}
                aria-hidden
                className="shrink-0 text-muted"
              />
            )}
            <m.article
              initial={{ opacity: 0, y: reduce ? 0 : 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.18, ease: 'easeOut' }}
              aria-current={active ? 'step' : undefined}
              className={`flex h-full w-72 flex-col gap-2 rounded-card bg-surface-2 p-4 ${active ? 'ring-1 ring-accent' : ''}`}
            >
              <header className="flex items-start justify-between gap-2">
                <h3 className="flex items-center gap-2 text-body-lg font-medium">
                  <span className="text-accent">{ICON[s.kind]}</span>
                  {TITLE[s.kind]}
                  {(s.kind === 'search' || s.kind === 'execute') && s.n > 1 && (
                    <span className="font-mono text-meta text-muted">
                      #{s.n}
                    </span>
                  )}
                </h3>
                <button
                  type="button"
                  onClick={() => onExplain(s.kind)}
                  className="-m-1 rounded-control p-1 text-muted transition-colors duration-(--dur-fast) hover:bg-text/8 hover:text-text"
                  aria-label={`Qué significa: ${TITLE[s.kind]}`}
                  title="¿Qué significa?"
                >
                  <Info size={16} aria-hidden />
                </button>
              </header>
              <p className="text-meta text-muted">{LEAD[s.kind]}</p>
              <Body step={s} active={active} expected={expected} />
            </m.article>
          </li>
        )
      })}
    </ol>
  )
}
