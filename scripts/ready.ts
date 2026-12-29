/**
 * Categorizes a run as ready and publishes its figures on cortex.wefaber.net.
 *
 *   bun scripts/ready.ts <run-id> --results docs/results-<date>.md [--baseline <run-id>] [--runs <dir>] [--dry-run]
 *
 * Needs the four router evals of the run (base, --copy-constraint, --search-check, both) and one
 * `answer_abstain` run on the same test set. Writes runs/<id>/category.json and dispatches
 * publish-run.yml in wefaber/cortex-site with your `gh` login.
 */
import { readdir } from 'node:fs/promises'
import { join } from 'node:path'
import { parseArgs } from 'node:util'

export interface Eval {
  run: string
  mode: string
  test: string
  overall: {
    n: number
    acc_action: number
    abstain_correct: number
    hallucination_rate: number
    per_action: Record<
      'answer' | 'search' | 'execute' | 'abstain',
      { precision: number }
    >
  }
  by_family: { codemode: { accuracy: number } }
}

export interface Evals {
  base: Eval
  copy: Eval
  check: Eval
  both: Eval
  /** No tools: what the run is compared against. */
  baseline: Eval
}

/** The same test file is written as `data-gen/...` or `..\data-gen\...` depending on where the eval ran. */
export const testSet = (path: string): string =>
  path.replaceAll('\\', '/').replace(/^(\.\.?\/)+/, '')

/** The figures the site shows: precision per choice in whole percent, everything else with one decimal. */
export function figures(id: string, results: string, evals: Evals) {
  const { base, copy, check, both, baseline } = evals
  for (const [name, e] of Object.entries(evals)) {
    if (
      e.overall.n !== both.overall.n ||
      testSet(e.test) !== testSet(both.test)
    )
      throw new Error(`${name} eval was measured on a different test set`)
    if (name !== 'baseline' && e.run !== id)
      throw new Error(`${name} eval belongs to ${e.run}, not ${id}`)
  }
  const date = /results-(\d{4}-\d{2}-\d{2})/.exec(results)?.[1]
  if (!date)
    throw new Error('--results must be docs/results-<YYYY-MM-DD>[-name].md')
  const percent = (ratio: number) => {
    if (!(ratio >= 0 && ratio <= 1))
      throw new Error(`an eval holds ${ratio} where a ratio goes`)
    return Math.round(ratio * 1000) / 10
  }
  const whole = (ratio: number) => Math.round(percent(ratio))
  const { per_action: actions } = both.overall
  return {
    id,
    variant: 'copy+check',
    date,
    source: `https://github.com/faku-org/cortex/blob/dev/${results}`,
    test: both.overall.n,
    action: percent(both.overall.acc_action),
    precision: {
      answer: whole(actions.answer.precision),
      search: whole(actions.search.precision),
      execute: whole(actions.execute.precision),
      abstain: whole(actions.abstain.precision),
    },
    rules: {
      names: {
        before: percent(base.by_family.codemode.accuracy),
        after: percent(copy.by_family.codemode.accuracy),
      },
      other: {
        before: percent(base.overall.abstain_correct),
        after: percent(check.overall.abstain_correct),
      },
      tools: {
        before: percent(baseline.overall.hallucination_rate),
        after: percent(both.overall.hallucination_rate),
      },
    },
  }
}

const readEval = async (path: string): Promise<Eval> => {
  if (!(await Bun.file(path).exists())) throw new Error(`missing ${path}`)
  return Bun.file(path).json()
}

async function findBaseline(runs: string, both: Eval): Promise<Eval> {
  const found: Eval[] = []
  for (const name of await readdir(runs)) {
    const file = Bun.file(join(runs, name, 'eval.json'))
    if (!(await file.exists())) continue
    const e: Eval = await file.json()
    if (
      e.mode === 'answer_abstain' &&
      testSet(e.test) === testSet(both.test) &&
      e.overall.n === both.overall.n
    )
      found.push(e)
  }
  const [only] = found
  if (found.length !== 1 || !only)
    throw new Error(
      `${found.length} answer_abstain runs on ${testSet(both.test)}: ${found.map((e) => e.run).join(', ') || 'none'}. Name one with --baseline.`,
    )
  return only
}

async function run(command: string[]): Promise<void> {
  const code = await Bun.spawn(command, {
    stdout: 'inherit',
    stderr: 'inherit',
  }).exited
  if (code !== 0) throw new Error(`${command.join(' ')} exited with ${code}`)
}

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      results: { type: 'string' },
      baseline: { type: 'string' },
      runs: { type: 'string', default: 'runs' },
      'dry-run': { type: 'boolean', default: false },
    },
  })
  const [id] = positionals
  const { results, runs } = values
  if (!id || !results)
    throw new Error(
      'usage: bun scripts/ready.ts <run-id> --results docs/results-<date>.md',
    )

  // The page links to the results, so they have to be public before the figures are.
  await run(['git', 'fetch', '--quiet', 'origin', 'dev'])
  await run(['git', 'cat-file', '-e', `origin/dev:${results}`])

  const variant = (name: string) =>
    readEval(join(runs, id, 'variants', `eval-${name}.json`))
  const both = await variant('copy-check')
  const data = figures(id, results, {
    base: await readEval(join(runs, id, 'eval.json')),
    copy: await variant('copy'),
    check: await variant('check'),
    both,
    baseline: values.baseline
      ? await readEval(join(runs, values.baseline, 'eval.json'))
      : await findBaseline(runs, both),
  })

  console.log(JSON.stringify(data, null, 2))
  if (values['dry-run']) return

  await run([
    'gh',
    'workflow',
    'run',
    'publish-run.yml',
    '--repo',
    'wefaber/cortex-site',
    '--field',
    `run=${JSON.stringify(data)}`,
  ])
  await Bun.write(
    join(runs, id, 'category.json'),
    `${JSON.stringify({ category: 'ready', results }, null, 2)}\n`,
  )
}

if (import.meta.main) await main()
