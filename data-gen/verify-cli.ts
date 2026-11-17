/**
 * Puntúa salidas del modelo con `verify.ts`. stdin: JSON `[{example, output}]`; stdout: JSON
 * `[{ok, reason, action}]` en el mismo orden. `output` es la salida cruda (token de acción + texto).
 */
import { verify } from './verify.ts'
import type { Example } from './types.ts'

const items = JSON.parse(await Bun.stdin.text()) as {
  example: Example
  output: string
}[]
const out = []
for (const it of items) out.push(await verify(it.example, it.output))
process.stdout.write(JSON.stringify(out))
process.exit(0)
