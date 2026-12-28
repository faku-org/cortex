/** Stand-in for train/live.py in tests: same line protocol, canned steps. */
const out = (ev: object) => process.stdout.write(JSON.stringify(ev) + '\n')
out({ type: 'ready', device: 'cpu' })
for await (const line of console) {
  const req = JSON.parse(line) as {
    id: string
    run: string
    prompt?: string
    kind?: string
    ids?: number[]
  }
  if (req.run === 'broken') {
    out({ id: req.id, type: 'error', message: 'no hay checkpoint' })
    continue
  }
  if (req.kind === 'inspect') {
    const ids = req.ids ?? [...(req.prompt ?? '')].map((c) => c.charCodeAt(0))
    out({
      id: req.id,
      type: 'inspect',
      run: req.run,
      tokens: ids.map((id) => ({ id, text: String(id), special: false })),
    })
    out({ id: req.id, type: 'done', seconds: 0 })
    continue
  }
  out({
    id: req.id,
    type: 'start',
    run: req.run,
    prompt: req.prompt,
    graph: 'reglas',
    copy_check: true,
    temperature: 1,
    device: 'cpu',
  })
  out({ id: 'other', type: 'token', text: 'not for this request' })
  out({
    id: req.id,
    type: 'route',
    probs: { answer: 0.1, search: 0.8, execute: 0.05, abstain: 0.05 },
    action: 'search',
    temperature: 1,
  })
  out({ id: req.id, type: 'done', seconds: 0.01 })
}

export {}
