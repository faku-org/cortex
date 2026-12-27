/** How one frame turns into another. */
import type { Frame, Orb } from './frame'
import { blendMoods } from './moods'

export const mix = (a: number, b: number, t: number) => a + (b - a) * t

/** Glass does not melt: an orb that was not there grows in its place, and one that leaves goes into the lead orb. */
function blendOrbs(a: Orb, b: Orb, t: number): Orb {
  if (a.r === 0) return { x: b.x, y: b.y, r: b.r * t }
  return { x: mix(a.x, b.x, t), y: mix(a.y, b.y, t), r: mix(a.r, b.r, t) }
}

export function blendFrames(a: Frame, b: Frame, t: number): Frame {
  if (t <= 0) return a
  if (t >= 1) return b
  return {
    orbs: a.orbs.map((orb, i) => blendOrbs(orb, b.orbs[i]!, t)),
    mood: blendMoods(a.mood, b.mood, t),
    detail: mix(a.detail, b.detail, t),
    net: mix(a.net, b.net, t),
  }
}
