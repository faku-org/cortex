import { afterAll, beforeAll, describe, expect, test } from 'bun:test'
import { appendFile, mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { Metric, RunSummary } from '../shared/types'
import { parseGpu } from './gpu'
import { createServer } from './index'
import { parseMetrics, splitLines } from './jsonl'
import { validId } from './runs'

const m = (step: number, split: 'train' | 'val' = 'train'): Metric => ({
  run: 'a',
  step,
  t: 1_700_000_000 + step,
  split,
  loss: 3 - step * 0.01,
  ppl: 20,
  lr: 1e-4,
  tokens_per_s: 40_000,
  vram_gb: 9,
})
const line = (x: Metric) => JSON.stringify(x) + '\n'

let dir: string
let server: ReturnType<typeof createServer>
let base: string

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'cortex-runs-'))
  await mkdir(join(dir, 'a'))
  await writeFile(join(dir, 'a', 'config.json'), '{"n_params":1000,"lr":0.1}')
  await writeFile(
    join(dir, 'a', 'metrics.jsonl'),
    line(m(1)) + line(m(2)) + '{"broken\n' + line(m(3, 'val')) + '{"step":4',
  )
  await mkdir(join(dir, 'empty'))
  server = createServer({
    port: 0,
    runsDir: dir,
    pollMs: 20,
    gpuCmd: [
      process.execPath,
      '-e',
      'console.log("RTX, 59, 137.5, 250, 98, 6000, 12227")',
    ],
  })
  base = `http://127.0.0.1:${server.port}`
})

afterAll(async () => {
  await server.stop(true)
  await rm(dir, { recursive: true, force: true })
})

describe('jsonl', () => {
  test('splitLines keeps the partial tail', () => {
    expect(splitLines('a\nb\nc')).toEqual({ lines: ['a', 'b'], rest: 'c' })
    expect(splitLines('abc')).toEqual({ lines: [], rest: 'abc' })
    expect(splitLines('a\n')).toEqual({ lines: ['a'], rest: '' })
  })
  test('parseMetrics skips blanks, junk and non-metrics', () => {
    const out = parseMetrics(['', '{bad', '{"x":1}', JSON.stringify(m(1))])
    expect(out).toHaveLength(1)
  })
  test('validId rejects traversal', () => {
    expect(validId('run-1_a.b')).toBe(true)
    expect(validId('_fixture')).toBe(true)
    expect(validId('..')).toBe(false)
    expect(validId('.hidden')).toBe(false)
    expect(validId('a/b')).toBe(false)
    expect(validId('')).toBe(false)
  })
})

describe('gpu', () => {
  test('a value the card does not report is null', () => {
    expect(parseGpu('RTX, 40, [N/A], [N/A], 0, 1, 2')?.watts).toBeNull()
  })
  test('anything else is no card', () => {
    expect(parseGpu('')).toBeNull()
    expect(parseGpu('NVIDIA-SMI has failed')).toBeNull()
  })
})

describe('http', () => {
  test('GET /health', async () => {
    const r = await fetch(`${base}/health`)
    expect(r.status).toBe(200)
    expect(await r.json()).toEqual({ ok: true })
  })

  test('GET /api/runs lists runs with config', async () => {
    const runs = (await (
      await fetch(`${base}/api/runs`)
    ).json()) as RunSummary[]
    const a = runs.find((r) => r.id === 'a')
    expect(a?.config?.n_params).toBe(1000)
    expect(a?.points).toBe(3)
    expect(a?.lastStep).toBe(3)
    const empty = runs.find((r) => r.id === 'empty')
    expect(empty?.config).toBeNull()
    expect(empty?.points).toBe(0)
  })

  test('GET metrics returns history and ignores partial/broken lines', async () => {
    const r = await fetch(`${base}/api/runs/a/metrics`)
    const body = (await r.json()) as Metric[]
    expect(body.map((x) => x.step)).toEqual([1, 2, 3])
  })

  test('GET /api/gpu tells the state of the card', async () => {
    const gpu = await (await fetch(`${base}/api/gpu`)).json()
    expect(gpu).toEqual({
      name: 'RTX',
      temperature: 59,
      watts: 137.5,
      wattsLimit: 250,
      use: 98,
      memoryUsed: 6000,
      memoryTotal: 12227,
    })
  })

  test('metrics of a run without file is empty; unknown run is 404', async () => {
    expect(
      await (await fetch(`${base}/api/runs/empty/metrics`)).json(),
    ).toEqual([])
    expect((await fetch(`${base}/api/runs/nope/metrics`)).status).toBe(404)
    expect(
      (await fetch(`${base}/api/runs/%2E%2E/metrics`)).status,
    ).toBeGreaterThanOrEqual(400)
    expect((await fetch(`${base}/nope`)).status).toBe(404)
  })
})

/** Reads an SSE body into parsed `{event, data}` frames until `until` is true. */
async function readSse(
  res: Response,
  until: (frames: { event: string; data: unknown }[]) => boolean,
) {
  const frames: { event: string; data: unknown }[] = []
  const reader = res.body!.getReader()
  const dec = new TextDecoder()
  let buf = ''
  const deadline = Date.now() + 3000
  while (Date.now() < deadline && !until(frames)) {
    const { value, done } = await reader.read()
    if (done) break
    buf += dec.decode(value)
    let i
    while ((i = buf.indexOf('\n\n')) !== -1) {
      const raw = buf.slice(0, i)
      buf = buf.slice(i + 2)
      const ev = raw.match(/^event: (.*)$/m)?.[1]
      const data = raw.match(/^data: (.*)$/m)?.[1]
      if (ev && data) frames.push({ event: ev, data: JSON.parse(data) })
    }
  }
  await reader.cancel()
  return frames
}

describe('sse', () => {
  test('replays history, then follows appends and joins partial lines', async () => {
    await mkdir(join(dir, 's'))
    const file = join(dir, 's', 'metrics.jsonl')
    await writeFile(file, line(m(1)) + line(m(2)))

    const ctrl = new AbortController()
    const res = await fetch(`${base}/api/runs/s/stream`, {
      signal: ctrl.signal,
    })
    expect(res.headers.get('content-type')).toContain('text/event-stream')

    const writer = (async () => {
      await Bun.sleep(80)
      const next = line(m(3))
      await appendFile(file, next.slice(0, 10)) // partial: must not be emitted yet
      await Bun.sleep(80)
      await appendFile(file, next.slice(10))
      await Bun.sleep(40)
      await appendFile(file, line(m(4)))
    })()

    const frames = await readSse(res, (f) =>
      f.some((x) => (x.data as Metric).step === 4),
    )
    await writer
    expect(frames[0]).toEqual({ event: 'history', data: [m(1), m(2)] })
    const live = frames
      .filter((f) => f.event === 'metric')
      .map((f) => (f.data as Metric).step)
    expect(live).toEqual([3, 4])
  })

  test('a truncated file is sent again, whole and in one piece', async () => {
    await mkdir(join(dir, 'cut'))
    const file = join(dir, 'cut', 'metrics.jsonl')
    await writeFile(file, line(m(1)) + line(m(2)) + line(m(3)))
    const res = await fetch(`${base}/api/runs/cut/stream`)
    setTimeout(() => void writeFile(file, line(m(1)) + line(m(2))), 80)
    const frames = await readSse(res, (f) => f.length >= 3)
    expect(frames.map(({ event }) => event)).toEqual([
      'history',
      'reset',
      'history',
    ])
    expect(frames[2]!.data).toEqual([m(1), m(2)])
  })

  test('waits for a file that does not exist yet', async () => {
    await mkdir(join(dir, 'late'))
    const res = await fetch(`${base}/api/runs/late/stream`)
    setTimeout(
      () => void writeFile(join(dir, 'late', 'metrics.jsonl'), line(m(1))),
      80,
    )
    const frames = await readSse(res, (f) =>
      f.some((x) => x.event === 'metric'),
    )
    expect(frames[0]).toEqual({ event: 'history', data: [] })
    expect(frames.at(-1)?.event).toBe('metric')
  })

  test('points thins the history; a bad value is 400', async () => {
    const res = await fetch(`${base}/api/runs/a/stream?points=1`)
    const [first] = await readSse(res, (f) => f.length >= 1)
    expect((first!.data as Metric[]).map(({ step }) => step)).toEqual([2, 3])
    const bad = await fetch(`${base}/api/runs/a/stream?points=x`)
    expect(bad.status).toBe(400)
  })

  test('from=end skips history', async () => {
    const res = await fetch(`${base}/api/runs/a/stream?from=end`)
    const frames = await readSse(res, (f) => f.length >= 1)
    expect(frames[0]).toEqual({ event: 'history', data: [] })
  })
})
