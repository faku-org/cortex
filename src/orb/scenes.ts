/** Where the orb is in every scene, and how it behaves there. */
import { blendFrames } from './blend'
import {
  LEAD,
  ORB_COUNT,
  RIVAL,
  type Frame,
  type Orb,
  type Viewport,
} from './frame'
import type { Mood } from './moods'

/** Also the names in the address: #/run/<id>/curva. */
export const SCENES = [
  'inicio',
  'curva',
  'mejoras',
  'comparar',
  'maquina',
] as const
export type Scene = (typeof SCENES)[number]

/** Keep in step with the media query in styles/upright.css. */
export const COMPACT_QUERY = '(aspect-ratio < 1)'

/** What the page and the run bring to the scenes. */
export interface Play {
  mood: Mood
  /** 0..1 of the training: in Inicio the orb rises with it. */
  progress: number
  /** 0..1: 1 while the run trains. */
  training: number
  /** Pixels free above the words of each scene. In Inicio, how far down they reach. */
  room: Readonly<Record<Scene, number>>
  /** Where Comparar leaves room for its two orbs: the rival's and the run's. */
  slots: readonly Orb[]
}

/** One orb, with the other inside it. */
const one = (orb: Orb, mood: Mood, detail: number, net: number): Frame => ({
  orbs: Array.from({ length: ORB_COUNT }, (_, i) =>
    i === LEAD ? orb : { ...orb, r: 0 },
  ),
  mood,
  detail,
  net,
})

type Pose = (viewport: Viewport, play: Play) => Frame

const POSES: Record<Scene, Pose> = {
  // The horizon: only the top of a ball wider than the text. It comes up as the training goes on.
  // While it trains the whole orb is under the words: what happens is at its centre.
  inicio({ width: w, height: h, compact }, play) {
    const { room, mood, progress, training } = play
    const r = compact ? Math.max(w * 0.7, h * 0.32) : w * 0.447
    const low = h * (compact ? 0.8 : 0.88)
    const high = Math.max(h * (compact ? 0.64 : 0.7), room.inicio + 32)
    const top = low + (Math.min(low, high) - low) * progress
    const floor = h * (compact ? 0.9 : 0.97)
    const whole = Math.max(
      h * 0.12,
      Math.min(w * 0.44, (floor - room.inicio - 32) / 2),
    )
    const mix = (a: number, b: number) => a + (b - a) * training
    const orb = {
      x: w / 2,
      y: mix(top + r, floor - whole),
      r: mix(r, whole),
    }
    return one(orb, mood, mix(1.9, 1.5), 0.7)
  },
  // Upright screens: the orb has the top, whole or cut by the edges, and never touches the words.
  curva({ width: w, height: h, compact }, { room, mood }) {
    const r = compact ? w * 0.74 : Math.max(w * 0.34, h * 0.56)
    const bottom = compact ? room.curva - 24 : h * 0.29
    return one({ x: w / 2, y: bottom - r, r }, mood, 2.3, 0.7)
  },
  // The one to look into: here the points have a list next to them.
  mejoras({ width: w, height: h, compact }, { room, mood }) {
    if (!compact) {
      const r = Math.min(w * 0.25, h * 0.43)
      return one({ x: w * 0.74, y: h * 0.53, r }, mood, 1.7, 1)
    }
    const r = Math.min(w * 0.44, room.mejoras * 0.44)
    return one({ x: w / 2, y: room.mejoras * 0.52, r }, mood, 1.5, 1)
  },
  comparar(viewport, { slots, mood }) {
    const away = { x: viewport.width / 2, y: viewport.height / 2, r: 0 }
    const orbs: Orb[] = [away, away]
    orbs[LEAD] = slots[LEAD] ?? away
    orbs[RIVAL] = slots[RIVAL] ?? away
    return { orbs, mood, detail: 1.4, net: 1 }
  },
  maquina({ width: w, height: h, compact }, { room, mood }) {
    const r = compact
      ? Math.min(w * 0.32, room.maquina * 0.38)
      : Math.min(w * 0.15, h * 0.29)
    const y = compact ? room.maquina * 0.53 : h * 0.57
    return one({ x: w / 2, y, r }, mood, 1.5, 0.8)
  },
}

export const sceneFrame = (scene: Scene, viewport: Viewport, play: Play) =>
  POSES[scene](viewport, play)

/** How far the way between two scenes bends, as part of it. */
const ARC = 0.08

/** Nothing goes in a straight line: the way bends to the side, the same coming and going. */
function bend(frame: Frame, from: Frame, to: Frame, t: number): Frame {
  const [a, b] = [from.orbs[LEAD]!, to.orbs[LEAD]!]
  const out = 4 * t * (1 - t) * ARC * (b.x < a.x ? -1 : 1)
  const [dx, dy] = [-(b.y - a.y) * out, (b.x - a.x) * out]
  return {
    ...frame,
    orbs: frame.orbs.map(({ x, y, r }) => ({ x: x + dx, y: y + dy, r })),
  }
}

/** The canvas at any point of the page: 1.5 is halfway between the second scene and the third. */
export function pageFrame(
  position: number,
  viewport: Viewport,
  play: Play,
): Frame {
  const last = SCENES.length - 1
  const index = Math.max(0, Math.min(last, Math.floor(position)))
  const from = sceneFrame(SCENES[index]!, viewport, play)
  if (index === last) return from
  const to = sceneFrame(SCENES[index + 1]!, viewport, play)
  const t = Math.min(1, Math.max(0, position - index))
  return bend(blendFrames(from, to, t), from, to, t)
}
