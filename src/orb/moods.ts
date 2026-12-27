/** How the orb behaves. It comes from the run: what it has learned, and whether it is training now. */
import { smooth } from '../motion/spring'

export interface Mood {
  /** How fast the currents inside run. 1 is awake. */
  speed: number
  /** How much the currents fold: low is smoke, high is a storm. */
  warp: number
  /** Strength of the waves that leave the core, and of the sparks in the cables. */
  pulse: number
  /** 0 green, 1 cyan, 2 violet. A little below 0 keeps the folds green too. */
  hue: number
  /** 1 is full light; lower goes grey and quiet. */
  energy: number
}

const mix = (a: number, b: number, t: number) => a + (b - a) * t

export function blendMoods(a: Mood, b: Mood, t: number): Mood {
  return {
    speed: mix(a.speed, b.speed, t),
    warp: mix(a.warp, b.warp, t),
    pulse: mix(a.pulse, b.pulse, t),
    hue: mix(a.hue, b.hue, t),
    energy: mix(a.energy, b.energy, t),
  }
}

/** Learned this much, the orb is as green as the one in cortex.wefaber.net. */
const GREEN_AT = 0.8

/** A model that knows nothing is a grey violet storm. As it learns it calms down, lights up and turns green. */
export function moodOf(learned: number, live: boolean): Mood {
  const t = smooth(Math.min(1, learned / GREEN_AT))
  return {
    speed: live ? 1 : 0.4,
    warp: mix(1.25, 0.85, t),
    pulse: live ? 0.7 : 0.2,
    hue: mix(1.9, -0.12, t),
    energy: mix(0.3, 1, t),
  }
}
