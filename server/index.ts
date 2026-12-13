import { join } from 'node:path'
import type { Inspect, LiveEvent } from '../shared/types'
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

export function createServer(opts: ServerOptions = {}) {
  const runsDir = opts.runsDir ?? join(root, 'runs')
  const dataDir = opts.dataDir ?? join(root, 'data-gen', 'out-rules')
  let worker: LiveWorker | null = null
  const getWorker = () =>
    (worker ??= new LiveWorker(
      opts.liveCmd ?? defaultLiveCmd(),
      opts.liveCwd ?? join(root, 'train'),
    ))

  return Bun.serve({
    hostname: '127.0.0.1',
    port: opts.port ?? 8787,
    idleTimeout: 0, // SSE: the stream is idle between steps
    async fetch(req) {
      const { pathname, searchParams } = new URL(req.url)
      if (req.method !== 'GET')
        return json({ error: 'method not allowed' }, 405)

      if (pathname === '/health') return json({ ok: true })
      if (pathname === '/api/live/models')
        return json(await listLiveModels(runsDir))
      if (pathname === '/api/live/examples')
        return json(await listLiveExamples(dataDir))
      if (pathname === '/api/live/run') {
        const run = searchParams.get('run') ?? ''
        const prompt = (searchParams.get('prompt') ?? '').trim()
        if (!validId(run)) return json({ error: 'invalid run id' }, 400)
        if (!prompt || prompt.length > 500)
          return json({ error: 'prompt vacío o de más de 500 caracteres' }, 400)
        const copy_check = searchParams.get('copy') === '1'
        const body = liveStream(
          getWorker(),
          { run, prompt, copy_check },
          req.signal,
        )
        return new Response(body, { headers: sseHeaders })
      }
      if (pathname === '/api/live/inspect') {
        const run = searchParams.get('run') ?? ''
        if (!validId(run)) return json({ error: 'invalid run id' }, 400)
        const idsParam = searchParams.get('ids')
        const prompt = (searchParams.get('prompt') ?? '').trim()
        let req: LiveRequest
        if (idsParam !== null) {
          const ids = idsParam.split(',').map(Number)
          if (
            ids.length === 0 ||
            ids.length > 1023 ||
            !ids.every((n) => Number.isInteger(n) && n >= 0)
          )
            return json({ error: 'ids inválidos' }, 400)
          req = { kind: 'inspect', run, ids }
        } else {
          if (!prompt || prompt.length > 2000)
            return json(
              { error: 'prompt vacío o de más de 2000 caracteres' },
              400,
            )
          req = { kind: 'inspect', run, prompt }
        }
        return inspectOnce(getWorker(), req)
      }
      if (pathname === '/api/runs') return json(await listRuns(runsDir))

      const m = pathname.match(/^\/api\/runs\/([^/]+)\/(metrics|stream)$/)
      if (!m) return json({ error: 'not found' }, 404)
      const [, id, kind] = m
      if (!id || !validId(id)) return json({ error: 'invalid run id' }, 400)
      if (!(await runExists(runsDir, id))) {
        return json({ error: 'run not found' }, 404)
      }

      if (kind === 'metrics') return json(await readMetrics(runsDir, id))

      const body = followMetrics({
        path: metricsPath(runsDir, id),
        pollMs: opts.pollMs,
        fromEnd: searchParams.get('from') === 'end',
        signal: req.signal,
      })
      return new Response(body, {
        headers: {
          'content-type': 'text/event-stream; charset=utf-8',
          'cache-control': 'no-cache, no-transform',
          'x-accel-buffering': 'no',
        },
      })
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
