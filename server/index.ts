import { join } from 'node:path'
import { listRuns, metricsPath, readMetrics, runExists, validId } from './runs'
import { followMetrics } from './stream'

export type ServerOptions = {
  port?: number
  runsDir?: string
  pollMs?: number
}

const json = (data: unknown, status = 200) => Response.json(data, { status })

export function createServer(opts: ServerOptions = {}) {
  const runsDir = opts.runsDir ?? join(import.meta.dir, '..', 'runs')

  return Bun.serve({
    hostname: '127.0.0.1',
    port: opts.port ?? 8787,
    idleTimeout: 0, // SSE: the stream is idle between steps
    async fetch(req) {
      const { pathname, searchParams } = new URL(req.url)
      if (req.method !== 'GET')
        return json({ error: 'method not allowed' }, 405)

      if (pathname === '/health') return json({ ok: true })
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
