import type { Action } from '../../shared/types'
import type { Step, Trace } from './live'

/** Plain-language names for the four actions. */
export const ACTION_LABEL: Record<Action, string> = {
  answer: 'Responder de memoria',
  search: 'Buscar en el grafo',
  execute: 'Calcular con un script',
  abstain: 'Decir que no sabe',
}

export const ACTION_ORDER: Action[] = ['answer', 'search', 'execute', 'abstain']

/** One line per model, for someone who has not read the experiment doc. */
export function modelBlurb(id: string): string {
  if (id === 'rules-pesos-v1')
    return 'Aprendió las reglas de memoria: quedaron guardadas en sus pesos.'
  if (id === 'rules-ref-v1')
    return 'Aprendió a buscar las reglas en el grafo en vez de memorizarlas.'
  if (id === 'router-125m-v1')
    return 'Router general, de control: nunca vio estas reglas.'
  return 'Router entrenado con este run.'
}

export const pct = (p: number) => `${Math.round(p * 100)} %`

export function resultText(v: unknown): string {
  return typeof v === 'string' ? v : JSON.stringify(v)
}

/** "What it did", in one paragraph, built from the steps. */
export function summarize(t: Trace): string {
  const parts: string[] = []
  for (const s of t.steps) {
    if (s.kind === 'decide')
      parts.push(
        `Eligió «${ACTION_LABEL[s.action].toLowerCase()}» con ${pct(s.probs[s.action])} de seguridad.`,
      )
    if (s.kind === 'search' && s.cards) {
      const top = s.cards[0]
      parts.push(
        s.notFound
          ? `Buscó «${s.query}» y no apareció nada que lo nombre, así que se frenó.`
          : top
            ? `Buscó «${s.query}» y encontró la tarjeta «${top.label}».`
            : `Buscó «${s.query}» y no encontró nada.`,
      )
    }
    if (s.kind === 'execute' && s.valid !== null)
      parts.push(
        !s.valid
          ? 'Escribió un script inválido, así que no se ejecutó.'
          : s.ran?.ok
            ? `Escribió un script, lo corrió y dio ${resultText(s.ran.result)}.`
            : 'Escribió un script, pero falló al correr.',
      )
    if (s.kind === 'answer' && s.text) parts.push(`Respondió «${s.text}».`)
    if (s.kind === 'outcome' && s.action === 'abstain')
      parts.push('Terminó diciendo que no sabe.')
  }
  return parts.join(' ')
}

export type Explainer = { title: string; body: string[] }

/** Long explanations for the side panel, one per kind of step. */
export const EXPLAIN: Record<Step['kind'] | 'cot', Explainer> = {
  cot: {
    title: '¿Dónde está el razonamiento?',
    body: [
      'Este modelo no escribe un razonamiento en texto antes de contestar, como hacen los modelos grandes con su «chain of thought». Es chico (125 millones de parámetros) y lo entrenamos para otra cosa: elegir bien qué hacer.',
      'Lo que ves en el diagrama es su cadena de decisiones: qué acción elige y con cuánta seguridad, qué busca, qué script escribe y qué le devuelven las herramientas. Cada paso es real: sale del modelo corriendo ahora en tu GPU.',
      'La idea del proyecto es justamente esa: que el conocimiento viva afuera, en el grafo, y que el modelo sepa cuándo ir a buscarlo y cuándo decir que no sabe.',
    ],
  },
  question: {
    title: 'La pregunta',
    body: [
      'El modelo recibe tu pregunta como texto. No tiene acceso a internet ni a nada más: solo a lo que le dan sus herramientas.',
    ],
  },
  decide: {
    title: 'La decisión',
    body: [
      'Antes de escribir nada, el modelo elige una de cuatro acciones: responder de memoria, buscar en el grafo, calcular con un script o decir que no sabe.',
      'Las barras son cuánta seguridad tiene en cada opción. Gana la más alta.',
      'Esos porcentajes están calibrados: si dice 90 %, en las pruebas acertó más o menos 9 de cada 10 veces que dijo 90 %. Para eso se ajusta un número llamado temperatura, que suaviza o afila las barras.',
    ],
  },
  search: {
    title: 'La búsqueda',
    body: [
      'El modelo escribe qué buscar. La búsqueda no la hace el modelo: un buscador por palabras (BM25, como un buscador clásico) recorre el grafo y devuelve las 3 tarjetas más parecidas, con su puntaje.',
      'Esas tarjetas se le pegan al modelo como si fueran parte de la conversación, y con eso sigue.',
      'Con la revisión prendida, si la primera tarjeta no nombra lo que buscó, se corta ahí y el modelo dice que no sabe. Así evita usar la tarjeta de otra cosa parecida, que era el error más común.',
    ],
  },
  next: {
    title: '¿Sigue o responde?',
    body: [
      'Después de ver el resultado de una herramienta, el modelo decide otra vez: ¿ya puede responder, o necesita calcular algo con lo que encontró?',
      'Esta decisión es la parte que todavía no está calibrada: en el experimento vimos que acá se equivoca más de lo que su seguridad indica.',
    ],
  },
  execute: {
    title: 'El script',
    body: [
      'El modelo no hace cuentas en la cabeza: escribe un programa corto (JavaScript) con la cuenta, y la computadora lo corre.',
      'Antes de correrlo se revisa que sea válido y que solo use lo permitido. Corre en una caja aislada, sin red ni archivos.',
      'Con la revisión de copia prendida, solo puede escribir números que aparecen en tu pregunta o en las tarjetas que encontró. Si quiere inventar un número, no puede.',
    ],
  },
  answer: {
    title: 'La respuesta',
    body: [
      'Con todo lo anterior a la vista, el modelo escribe la respuesta final.',
    ],
  },
  outcome: {
    title: 'El resultado',
    body: [
      'Cómo terminó: con una respuesta, o diciendo que no sabe. Si elegiste un ejemplo, se compara con la respuesta correcta.',
      'Decir que no sabe cuando de verdad no hay información es un acierto, no un error: es lo que un modelo inventor no hace.',
    ],
  },
}
