import { afterAll, beforeAll, expect, test } from 'bun:test'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { LiveEvent } from '../shared/types'
import { createServer } from './index'

let dir: string
let server: ReturnType<typeof createServer>
let base: string

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'cortex-live-'))
  const runs = join(dir, 'runs')
  for (const [id, cal] of [
    ['rules-ref-v1', true],
    ['base-only', false],
  ] as const) {
    await mkdir(join(runs, id, 'ckpt'), { recursive: true })
    await writeFile(join(runs, id, 'ckpt', 'best.pt'), 'x')
    if (cal) await writeFile(join(runs, id, 'calibration.json'), '{}')
  }
  const data = join(dir, 'data')
  await mkdir(data)
  const ex = (prompt: string, name: string, target = 'execute') =>
    JSON.stringify({
      prompt,
      target_action: target,
      rule: { name },
      verify: { expected: { value: 2 } },
    })
  await writeFile(
    join(data, 'test-nuevas.jsonl'),
    [ex('a', 'r1'), ex('b', 'r1'), ex('c', 'r2')].join('\n'),
  )
  await writeFile(
    join(data, 'test-inexistentes.jsonl'),
    ex('z', 'zz', 'abstain'),
  )
  server = createServer({
    port: 0,
    runsDir: runs,
    dataDir: data,
    liveCmd: [
      process.execPath,
      join(import.meta.dir, 'fixtures', 'fake-live.ts'),
    ],
    liveCwd: import.meta.dir,
  })
  base = `http://127.0.0.1:${server.port}`
})

afterAll(async () => {
  await server.stop(true)
  await rm(dir, { recursive: true, force: true })
})

async function events(url: string): Promise<LiveEvent[]> {
  const res = await fetch(url)
  expect(res.headers.get('content-type')).toContain('text/event-stream')
  const text = await res.text() // the stream closes after done/error
  return text
    .split('\n')
    .filter((l) => l.startsWith('data: '))
    .map((l) => JSON.parse(l.slice(6)) as LiveEvent)
}

test('models: only runs with a checkpoint and a calibration', async () => {
  const res = await fetch(`${base}/api/live/models`)
  expect(await res.json()).toEqual([{ id: 'rules-ref-v1', graph: 'reglas' }])
})

test('examples: one per rule, abstain targets have no expected value', async () => {
  const res = await fetch(`${base}/api/live/examples`)
  const ex = (await res.json()) as { prompt: string; expected: string | null }[]
  expect(ex.map((e) => e.prompt)).toEqual(['a', 'c', 'z'])
  expect(ex.map((e) => e.expected)).toEqual(['2', '2', null])
})

test('run: streams only its own events, ends at done', async () => {
  const evs = await events(
    `${base}/api/live/run?run=rules-ref-v1&prompt=hola&copy=1`,
  )
  expect(evs.map((e) => e.type)).toEqual(['start', 'route', 'done'])
})

test('runs are queued on one worker', async () => {
  const [a, b] = await Promise.all([
    events(`${base}/api/live/run?run=rules-ref-v1&prompt=uno`),
    events(`${base}/api/live/run?run=rules-ref-v1&prompt=dos`),
  ])
  expect(a.at(-1)?.type).toBe('done')
  expect(b.at(-1)?.type).toBe('done')
  const pa = a[0]
  expect(pa?.type === 'start' && pa.prompt).toBe('uno')
})

test('worker errors end the stream; bad input is a 400', async () => {
  const evs = await events(`${base}/api/live/run?run=broken&prompt=x`)
  expect(evs).toEqual([{ type: 'error', message: 'no hay checkpoint' }])
  expect((await fetch(`${base}/api/live/run?run=../x&prompt=x`)).status).toBe(
    400,
  )
  expect(
    (await fetch(`${base}/api/live/run?run=rules-ref-v1&prompt=`)).status,
  ).toBe(400)
})
