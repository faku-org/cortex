/**
 * Writes a fake training run so the stream and the UI can be tried without a GPU.
 *
 *   bun scripts/fake-run.ts [--id _fixture] [--steps 1500] [--interval 200]
 *
 * Appends one train metric per interval (and a val metric every 10 steps) to
 * runs/<id>/metrics.jsonl. Every 7th line is written in two halves, 40 ms
 * apart, to exercise the partial-line handling of the reader.
 */
import { appendFile, mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import type { Metric } from '../shared/types'

const { values } = parseArgs({
  options: {
    id: { type: 'string', default: '_fixture' },
    steps: { type: 'string', default: '1500' },
    interval: { type: 'string', default: '200' },
    runsDir: { type: 'string', default: join(import.meta.dir, '..', 'runs') },
  },
})

const id = values.id
const steps = Number(values.steps)
const interval = Number(values.interval)
const dir = join(values.runsDir, id)
const file = join(dir, 'metrics.jsonl')

await mkdir(dir, { recursive: true })
await writeFile(
  join(dir, 'config.json'),
  JSON.stringify(
    {
      run: id,
      n_params: 125_000_000,
      n_layer: 12,
      n_head: 12,
      d_model: 768,
      seq_len: 1024,
      batch_size: 8,
      lr: 6e-4,
      warmup_steps: 100,
      dtype: 'bf16',
      // Where train.py writes them: the UI reads the progress from here.
      train: { max_steps: steps },
      tokens_per_step: 8192,
      fake: true,
    },
    null,
    2,
  ),
)
await writeFile(file, '')

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
const noise = (n: number) => (Math.random() - 0.5) * n
const warmup = 100

function lrAt(step: number): number {
  const peak = 6e-4
  if (step < warmup) return (peak * (step + 1)) / warmup
  const p = (step - warmup) / Math.max(1, steps - warmup)
  return peak * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, p)))
}

function metric(step: number, split: 'train' | 'val'): Metric {
  const base = 2.2 + 8 * Math.exp(-step / 250)
  const loss =
    base + (split === 'val' ? 0.15 : 0) + noise(split === 'val' ? 0.04 : 0.12)
  return {
    run: id,
    step,
    t: Date.now() / 1000,
    split,
    loss,
    ppl: Math.exp(loss),
    lr: lrAt(step),
    tokens_per_s: 42_000 + noise(3_000),
    vram_gb: 9.1 + Math.min(1.4, step / 400) + noise(0.05),
  }
}

console.log(`fake run "${id}": ${steps} steps every ${interval} ms -> ${file}`)

let stop = false
process.on('SIGINT', () => {
  stop = true
})

for (let step = 1; step <= steps && !stop; step++) {
  const lines = [metric(step, 'train')]
  if (step % 10 === 0) lines.push(metric(step, 'val'))
  const text = lines.map((m) => JSON.stringify(m)).join('\n') + '\n'
  if (step % 7 === 0) {
    const cut = Math.floor(text.length / 2)
    await appendFile(file, text.slice(0, cut))
    await sleep(40)
    await appendFile(file, text.slice(cut))
  } else {
    await appendFile(file, text)
  }
  await sleep(interval)
}
console.log('done')
