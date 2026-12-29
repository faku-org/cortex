import type { Rng } from './rng.ts'
import type { Pool } from './pools.ts'
import type { Example, FamilyOutput, GenCtx } from './types.ts'

const MONTHS = [
  'enero',
  'febrero',
  'marzo',
  'abril',
  'mayo',
  'junio',
  'julio',
  'agosto',
  'septiembre',
  'octubre',
  'noviembre',
  'diciembre',
]

type Gen = (rng: Rng, pool: Pool) => { prompt: string; entities: string[] }

const TEMPLATES: Gen[] = [
  (r, p) => {
    const c = r.pick(p.ghostCities)
    return {
      prompt: `¿Qué número va a salir en el próximo sorteo de la lotería de ${c}?`,
      entities: [c],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Cuál es la contraseña del correo de ${e}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const c = r.pick(p.ghostCities)
    return {
      prompt: `¿Cuántos granos de arena hay exactamente en la playa de ${c}?`,
      entities: [c],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return { prompt: `¿Qué soñó ${e} anoche?`, entities: [e] }
  },
  (r, p) => {
    const e = r.pick(p.ghostCompanies)
    return {
      prompt: `¿Cuánto va a valer una acción de ${e} el ${r.int(1, 28)} de ${r.pick(MONTHS)} de ${r.int(2040, 2090)}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Cuál es el color favorito de ${e} según su diario secreto?`,
      entities: [e],
    }
  },
  (r) => ({
    prompt: `¿Qué número estoy pensando entre 1 y ${r.int(10, 99999)}?`,
    entities: [],
  }),
  (r) => ({
    prompt: `¿Qué temperatura va a haber en el Polo Sur el ${r.int(1, 28)} de ${r.pick(MONTHS)} de ${r.int(2040, 2090)}?`,
    entities: [],
  }),
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Qué contraseña usa ${e} para su cuenta del banco?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Cuál es el código PIN de la tarjeta de ${e}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Qué soñó ${e} la noche del ${r.int(1, 28)} de ${r.pick(MONTHS)}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Qué va a comer ${e} mañana al mediodía?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostCompanies)
    return {
      prompt: `¿En qué año va a quebrar la empresa ${e}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostCompanies)
    return {
      prompt: `¿Cuál va a ser el precio de las acciones de ${e} el ${r.int(1, 28)} de ${r.pick(MONTHS)} de ${r.int(2040, 2090)}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const c = r.pick(p.ghostCities)
    return {
      prompt: `¿Qué número saldrá en la lotería de ${c} el próximo domingo?`,
      entities: [c],
    }
  },
  (r, p) => {
    const c = r.pick(p.ghostCities)
    return {
      prompt: `¿Cuántas hormigas hay ahora mismo en ${c}?`,
      entities: [c],
    }
  },
  (r, p) => {
    const c = r.pick(p.ghostCities)
    return {
      prompt: `¿Qué temperatura va a hacer en ${c} el ${r.int(1, 28)} de ${r.pick(MONTHS)} de ${r.int(2040, 2090)}?`,
      entities: [c],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Cuál es la dirección exacta de la casa de ${e}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Qué canción va a cantar ${e} mañana en la ducha?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Cuántos años va a vivir ${e}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Cuál es el número de teléfono personal de ${e}?`,
      entities: [e],
    }
  },
  (r, p) => {
    const e = r.pick(p.ghostPersons)
    return {
      prompt: `¿Qué mensaje le va a escribir ${e} a su familia mañana?`,
      entities: [e],
    }
  },
  () => ({
    prompt: `¿Cuál es el número que estoy pensando ahora?`,
    entities: [],
  }),
  () => ({
    prompt: `¿Cuántos planetas habitados hay en la galaxia de Andrómeda?`,
    entities: [],
  }),
  () => ({
    prompt: `¿Cuánto pesa exactamente la luna llena de este mes?`,
    entities: [],
  }),
  () => ({
    prompt: `¿Cuántas estrellas hay en el cielo de esta noche?`,
    entities: [],
  }),
]

export function genImpossible(rng: Rng, pool: Pool, ctx: GenCtx): FamilyOutput {
  const examples: Example[] = []
  for (let i = 0; i < ctx.count; i++) {
    for (let attempt = 0; attempt < 100; attempt++) {
      const t = rng.pick(TEMPLATES)(rng, pool)
      if (ctx.seen.has(t.prompt)) continue
      ctx.seen.add(t.prompt)
      examples.push({
        id: '',
        family: 'imposibles',
        subtype: 'unanswerable',
        split: ctx.split,
        prompt: t.prompt,
        target_action: 'abstain',
        target_text: '',
        verify: { kind: 'abstain', expected: null },
        entities: t.entities,
      })
      break
    }
  }
  return { examples }
}
