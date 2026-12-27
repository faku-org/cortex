/** One frame of the canvas: where the orbs are and how they behave. */
import type { Mood } from './moods'

/** There are always two. Where only one shows, the other waits inside it with no size. */
export const ORB_COUNT = 2

/** The run on the page. The other orb is the run it is compared with. */
export const LEAD = 1
export const RIVAL = 0

export interface Viewport {
  width: number
  height: number
  compact: boolean
}

export interface Orb {
  x: number
  y: number
  r: number
}

export interface Frame {
  orbs: readonly Orb[]
  mood: Mood
  /** How many folds fit in one orb: large orbs need more of them to look large. */
  detail: number
  /** How much the net inside shows, 0..1. */
  net: number
}

/** The orb under a point, the way the shader sees it: spheres on one plane, so the one that stands out most. */
export function orbAt(orbs: readonly Orb[], x: number, y: number): number {
  let best = 0
  let found = -1
  orbs.forEach((orb, i) => {
    if (orb.r < 0.5) return
    const height = orb.r ** 2 - (x - orb.x) ** 2 - (y - orb.y) ** 2
    if (height <= 0 || height < best) return
    best = height
    found = i
  })
  return found
}
