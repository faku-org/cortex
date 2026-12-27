import { join } from 'node:path'
import type { Inspect, LiveEvent } from '../shared/types'
import { gpuReader } from './gpu'
import {
  listLiveExamples,
  listLiveModels,
  LiveWorker,
  type LiveRequest,
} from './live'
import { listRuns, metricsPath, readMetrics, runExists, validId } from './runs'
import { followMetrics } from './stream'

export type ServerOptions = {
  port?: number
  runsDir?: string
  pollMs?: number
  /** Command for the live worker (default: train/.venv python + live.py). */
  liveCmd?: string[]
  liveCwd?: string
  /** Folder with the test-*.jsonl of the references experiment. */
  dataDir?: string
  /** Command that prints the state of the graphics card (default: nvidia-smi). */
  gpuCmd?: string[]
}

const root = join(import.meta.dir, '..')
const json = (data: unknown, status = 200) => Response.json(data, { status })
const sseHeaders = {
  'content-type': 'text/event-stream; charset=utf-8',
  'cache-control': 'no-cache, no-transform',
  'x-accel-buffering': 'no',
}

function defaultLiveCmd(): string[] {
  const venv =
    process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'
  const py = process.env.CORTEX_PY ?? join(root, 'train', '.venv', venv)
  return [py, 'live.py']
}

const enc = new TextEncoder()

/** SSE with one `live` event per step; closes after `done` or `error`. */
function liveStream(
  worker: LiveWorker,
  req: { run: string; prompt: string; copy_check: boolean },
  signal: AbortSignal,
): ReadableStream<Uint8Array> {
  return new ReadableStream<Uint8Array>({
    start(ctrl) {
      let open = true
      signal.addEventListener('abort', () => {
        open = false
      })
      const send = (ev: LiveEvent) => {
        if (!open) return
        ctrl.enqueue(enc.encode(`event: live\ndata: ${JSON.stringify(ev)}\n\n`))
        if (ev.type === 'done' || ev.type === 'error') {
          open = false
          ctrl.close()
        }
      }
      void worker.run(req, send)
    },
  })
}

/** One instrumented pass as plain JSON: the `inspect` event, or the worker's error as a 422. */
async function inspectOnce(
  worker: LiveWorker,
  req: LiveRequest,
): Promise<Response> {
  let result: Inspect | null = null
  let error: string | null = null
  await worker.run(req, (ev) => {
    if (ev.type === 'inspect') result = ev
    if (ev.type === 'error') error = ev.message
  })
  if (result) return json(result)
  return json({ error: error ?? 'el modelo no devolvió nada' }, 422)
}

interface Context {
  runsDir: string
  dataDir: string
  pollMs?: number
  readGpu: ReturnType<typeof gpuReader>
  getWorker: () => LiveWorker
}

/** What a request asks for, once the path has chosen who answers. */
interface Ask {
  params: URLSearchParams
  signal: AbortSignal
}

type Answer = (context: Context, ask: Ask) => Response | Promise<Response>

const bad = (error: string) => json({ error }, 400)

const answerRun: Answer = ({ getWorker }, { params, signal }) => {
  const run = params.get('run') ?? ''
  const prompt = (params.get('prompt') ?? '').trim()
  if (!validId(run)) return bad('invalid run id')
  if (!prompt || prompt.length > 500)
    return bad('prompt vacío o de más de 500 caracteres')
  const copy_check = params.get('copy') === '1'
  const body = liveStream(getWorker(), { run, prompt, copy_check }, signal)
  return new Response(body, { headers: sseHeaders })
}

const validTokens = (ids: number[]) =>
  ids.length > 0 &&
  ids.length <= 1023 &&
  ids.every((n) => Number.isInteger(n) && n >= 0)

const answerInspect: Answer = ({ getWorker }, { params }) => {
  const run = params.get('run') ?? ''
  if (!validId(run)) return bad('invalid run id')
  const list = params.get('ids')
  if (list !== null) {
    const ids = list.split(',').map(Number)
    if (!validTokens(ids)) return bad('ids inválidos')
    return inspectOnce(getWorker(), { kind: 'inspect', run, ids })
  }
  const prompt = (params.get('prompt') ?? '').trim()
  if (!prompt || prompt.length > 2000)
    return bad('prompt vacío o de más de 2000 caracteres')
  return inspectOnce(getWorker(), { kind: 'inspect', run, prompt })
}

const ANSWERS: Record<string, Answer> = {
  '/health': () => json({ ok: true }),
  '/api/gpu': async ({ readGpu }) => json(await readGpu()),
  '/api/live/models': async ({ runsDir }) =>
    json(await listLiveModels(runsDir)),
  '/api/live/examples': async ({ dataDir }) =>
    json(await listLiveExamples(dataDir)),
  '/api/live/run': answerRun,
  '/api/live/inspect': answerInspect,
  '/api/runs': async ({ runsDir }) => json(await listRuns(runsDir)),
}

/** `/api/runs/:id/metrics` and `/api/runs/:id/stream`. */
async function answerMetrics(
  { runsDir, pollMs }: Context,
  { params, signal }: Ask,
  [id, kind]: [id: string, kind: string],
): Promise<Response> {
  if (!validId(id)) return bad('invalid run id')
  if (!(await runExists(runsDir, id)))
    return json({ error: 'run not found' }, 404)
  if (kind === 'metrics') return json(await readMetrics(runsDir, id))

  const points = Number(params.get('points') ?? 0)
  if (!Number.isInteger(points) || points < 0) return bad('invalid points')
  const body = followMetrics({
    path: metricsPath(runsDir, id),
    pollMs,
    fromEnd: params.get('from') === 'end',
    points: points || undefined,
    signal,
  })
  return new Response(body, { headers: sseHeaders })
}

export function createServer(opts: ServerOptions = {}) {
  let worker: LiveWorker | null = null
  const context: Context = {
    runsDir: opts.runsDir ?? join(root, 'runs'),
    dataDir: opts.dataDir ?? join(root, 'data-gen', 'out-rules'),
    pollMs: opts.pollMs,
    readGpu: gpuReader(opts.gpuCmd),
    getWorker: () =>
      (worker ??= new LiveWorker(
        opts.liveCmd ?? defaultLiveCmd(),
        opts.liveCwd ?? join(root, 'train'),
      )),
  }

  return Bun.serve({
    hostname: '127.0.0.1',
    port: opts.port ?? 8787,
    idleTimeout: 0, // SSE: the stream is idle between steps
    fetch(req) {
      const { pathname, searchParams: params } = new URL(req.url)
      if (req.method !== 'GET')
        return json({ error: 'method not allowed' }, 405)
      const ask = { params, signal: req.signal }
      if (Object.hasOwn(ANSWERS, pathname))
        return ANSWERS[pathname]!(context, ask)
      const [, id, kind] =
        pathname.match(/^\/api\/runs\/([^/]+)\/(metrics|stream)$/) ?? []
      return id && kind
        ? answerMetrics(context, ask, [id, kind])
        : json({ error: 'not found' }, 404)
    },
  })
}

if (import.meta.main) {
  const server = createServer({
    port: Number(process.env.CORTEX_PORT ?? 8787),
    runsDir: process.env.CORTEX_RUNS_DIR,
  })
  console.log(`cortex server on http://${server.hostname}:${server.port}`)
}
