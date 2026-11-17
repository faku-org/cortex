/**
 * Tokens de acción del router. Se agregan al vocabulario del modelo como
 * tokens especiales (fase 5). Un ejemplo de entrenamiento es:
 *
 *   <prompt> <|action|> <target_text>
 *
 * - `<|answer|>`  responde con lo que hay en los pesos; target_text = la respuesta.
 * - `<|search|>`  consulta la memoria (WeGraph `search_graph`); target_text = la consulta.
 * - `<|execute|>` escribe un script de Code Mode (cuerpo de función async que usa
 *                 `codemode.*` según `client.d.ts`); target_text = el script.
 * - `<|abstain|>` "no sé" calibrado; target_text = "" (el modelo emite solo el token).
 */
export const ANSWER = '<|answer|>'
export const SEARCH = '<|search|>'
export const EXECUTE = '<|execute|>'
export const ABSTAIN = '<|abstain|>'

export const ACTIONS = ['answer', 'search', 'execute', 'abstain'] as const
export type Action = (typeof ACTIONS)[number]

export const ACTION_TOKENS: Record<Action, string> = {
  answer: ANSWER,
  search: SEARCH,
  execute: EXECUTE,
  abstain: ABSTAIN,
}

/** Secuencia objetivo completa para un par (acción, texto). */
export function formatTarget(action: Action, text: string): string {
  return ACTION_TOKENS[action] + text
}
