import type { Action } from './tokens.ts'
import type { Split } from './pools.ts'
import type { World } from './world.ts'

export type Family = 'hechos' | 'aritmetica' | 'codemode' | 'imposibles'
export const FAMILIES: readonly Family[] = [
  'hechos',
  'aritmetica',
  'codemode',
  'imposibles',
]

/** Cómo se decide si la salida del modelo es correcta. */
export type Verify =
  /** `answer`: el texto coincide con `expected` (normalizado: acentos, mayúsculas, punto final). */
  | { kind: 'answer_exact'; expected: string }
  /** `search`: la consulta menciona la entidad; `node` es el nodo del grafo que debe recuperar. */
  | { kind: 'search_query'; expected: { entity: string; node: string } }
  /** `execute`: el script corre en el sandbox contra `world` y devuelve `value`. */
  | { kind: 'script_result'; expected: { value: unknown; world: World | null } }
  /** `abstain`: alcanza con emitir `<|abstain|>`. */
  | { kind: 'abstain'; expected: null }

export interface Example {
  id: string
  family: Family
  /** Subfamilia: `in_weights`, `held_out`, `unknown`, `easy`, `hard`, `open_count`, ... */
  subtype: string
  split: Split
  prompt: string
  context?: string
  target_action: Action
  target_text: string
  verify: Verify
  /** Entidades ficticias que usa el ejemplo (para auditar fuga entre splits). */
  entities: string[]
}

export interface GraphNode {
  id: string
  type: 'Conocimiento'
  label: string
  content: string
  certainty: number
  tags: string[]
}

/** Salida parcial de una familia para un split. */
export interface FamilyOutput {
  examples: Example[]
  /** Enunciados que entran al corpus de preentrenamiento (hechos `in_weights`). */
  corpus?: string[]
  /** Nodos que solo viven en el grafo (hechos `held_out`). */
  graph?: GraphNode[]
}

export interface GenCtx {
  split: Split
  count: number
  /** Prompts ya usados en cualquier split: evita duplicados y fuga por prompt idéntico. */
  seen: Set<string>
}
