import { Button, Tile } from '@wefaber/ui'
import { Download, Pause, Play, Shuffle } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Studio, type Look } from '../orb/studio'

/** Pixels of the preview: twice what it measures at most, for sharp screens. */
const PREVIEW = 1000
const SIZES = [512, 1024, 2048, 4096] as const

const CLOUDS = [
  { value: 'none', label: 'Sin nube' },
  { value: 'rest', label: 'En reposo' },
  { value: 'training', label: 'Entrenando' },
] as const
const SCHEMES = [
  { value: 'dark', label: 'Noche' },
  { value: 'light', label: 'Día' },
] as const
const GROUNDS = [
  { value: false, label: 'Transparente' },
  { value: true, label: 'Liso' },
] as const
const GLOWS = [
  { value: true, label: 'Con brillo' },
  { value: false, label: 'Solo la esfera' },
] as const

const FIRST: Look = {
  cloud: 'training',
  learned: 0.6,
  glow: true,
  ground: false,
}

const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches

interface ChoiceProps<T> {
  name: string
  options: readonly { value: T; label: string }[]
  value: T
  onChange: (value: T) => void
}

function Choice<T extends string | number | boolean>({
  name,
  options,
  value,
  onChange,
}: ChoiceProps<T>) {
  return (
    <fieldset className="choice">
      <legend>{name}</legend>
      {options.map((option) => (
        <label key={option.label}>
          <input
            className="sr-only"
            type="radio"
            name={name}
            checked={option.value === value}
            onChange={() => onChange(option.value)}
          />
          {option.label}
        </label>
      ))}
    </fieldset>
  )
}

interface LookOptionsProps {
  look: Look
  change: (part: Partial<Look>) => void
}

/** What the orb shows, whatever its theme and size. */
function LookOptions({ look, change }: LookOptionsProps) {
  return (
    <>
      <Choice
        name="Por dentro"
        options={CLOUDS}
        value={look.cloud}
        onChange={(cloud) => change({ cloud })}
      />
      <label className="studio-range">
        <span>Aprendido</span>
        <input
          type="range"
          min={0}
          max={100}
          value={Math.round(look.learned * 100)}
          onChange={({ target }) =>
            change({ learned: Number(target.value) / 100 })
          }
        />
        <output>{Math.round(look.learned * 100)} %</output>
      </label>
      <Choice
        name="Alrededor"
        options={GLOWS}
        value={look.glow}
        onChange={(glow) => change({ glow })}
      />
      <Choice
        name="Fondo"
        options={GROUNDS}
        value={look.ground}
        onChange={(ground) => change({ ground })}
      />
    </>
  )
}

function download(image: Blob, name: string) {
  const url = URL.createObjectURL(image)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}

/** The orb on its canvas, what it shows, and the way out to a file. */
function useStudio() {
  const canvas = useRef<HTMLCanvasElement>(null)
  const studio = useRef<Studio | null>(null)
  const [look, setLook] = useState(FIRST)
  const [scheme, setScheme] = useState<'dark' | 'light'>('dark')
  const [size, setSize] = useState<number>(2048)
  const [playing, setPlaying] = useState(() => !still())
  const [status, setStatus] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    studio.current = Studio.open(canvas.current!, PREVIEW, FIRST)
    if (!studio.current) setStatus('Este navegador no tiene WebGL 2.')
    return () => studio.current?.close()
  }, [])
  useEffect(() => {
    if (!studio.current) return
    studio.current.look = look
    studio.current.playing = playing && !busy
  })

  const change = (part: Partial<Look>) =>
    setLook((now) => ({ ...now, ...part }))

  const save = async () => {
    if (!studio.current) return
    setBusy(true)
    setStatus('Preparando la imagen…')
    // Let the page say so first: a large image holds it for a moment.
    await new Promise((done) => setTimeout(done, 60))
    try {
      const name = `cortex-orbe-${scheme === 'dark' ? 'noche' : 'dia'}-${size}.png`
      download(await studio.current.png(size), name)
      setStatus(`Listo: ${name}`)
    } catch (error) {
      setStatus(
        `No se pudo exportar: ${error instanceof Error ? error.message : error}. Probá con un tamaño más chico.`,
      )
    }
    setBusy(false)
  }

  return {
    canvas,
    look,
    change,
    scheme,
    setScheme,
    size,
    setSize,
    playing,
    toggle: () => setPlaying(!playing),
    shuffle: () => studio.current?.shuffle(),
    status,
    busy,
    save,
  }
}

export function OrbPage() {
  const { canvas, look, change, scheme, setScheme, size, setSize, ...run } =
    useStudio()

  return (
    <Tile title="Exportar el orbe">
      <div className="studio">
        <canvas
          ref={canvas}
          role="img"
          aria-label="El orbe de Cortex"
          style={{ colorScheme: scheme }}
          data-ground={look.ground ? '' : undefined}
        />
        <div className="studio-options">
          <Choice
            name="Tema"
            options={SCHEMES}
            value={scheme}
            onChange={setScheme}
          />
          <LookOptions look={look} change={change} />
          <Choice
            name="Píxeles"
            options={SIZES.map((value) => ({ value, label: String(value) }))}
            value={size}
            onChange={setSize}
          />
          <div className="studio-actions">
            <Button size="lg" variant="ghost" onClick={run.toggle}>
              {run.playing ? (
                <Pause size={16} aria-hidden />
              ) : (
                <Play size={16} aria-hidden />
              )}
              {run.playing ? 'Pausar' : 'Seguir'}
            </Button>
            <Button size="lg" variant="ghost" onClick={run.shuffle}>
              <Shuffle size={16} aria-hidden />
              Otra toma
            </Button>
            <Button
              size="lg"
              variant="primary"
              disabled={run.busy}
              onClick={run.save}
            >
              <Download size={16} aria-hidden />
              Descargar PNG
            </Button>
          </div>
          <p className="note" aria-live="polite">
            {run.status}
          </p>
        </div>
      </div>
    </Tile>
  )
}
