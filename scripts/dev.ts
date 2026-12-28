/** `bun run dev`: Vite (5173) + API server (8787, watch mode), one Ctrl+C stops both. */
const bun = process.execPath

const procs = [
  Bun.spawn([bun, '--watch', 'server/index.ts'], {
    stdio: ['inherit', 'inherit', 'inherit'],
  }),
  Bun.spawn([bun, 'x', '--bun', 'vite'], {
    stdio: ['inherit', 'inherit', 'inherit'],
  }),
]

const stopAll = () => {
  for (const p of procs) p.kill()
}
process.on('SIGINT', stopAll)
process.on('SIGTERM', stopAll)

// If either dies, take the other down and propagate the exit code.
const code = await Promise.race(procs.map((p) => p.exited))
stopAll()
process.exit(code)
