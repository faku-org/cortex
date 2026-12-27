/**
 * The small orbs that live inside the orb. Each one is born near the core, drifts until it touches the wall and
 * melts into it. The hit leaves a stain of its colour that spreads like ink in water. Positions are in radii.
 */
import { clamp01, smooth } from '../motion/spring'

/** Keep in step with DROPS in shader.ts, which reads it from here. */
export const DROP_COUNT = 3

type Vec3 = [x: number, y: number, z: number]

interface Drop {
  at: Vec3
  velocity: Vec3
  size: number
  hue: number
  /** Seconds since it was born. Negative while it waits. */
  age: number
  /** Seconds since it touched the wall, or null while it travels. */
  melting: number | null
  hit: { at: Vec3; hue: number; age: number }
}

const WALL = 0.9
const GROW = 1.4
const MELT = 0.9
const LONG_AGO = 100

const scale = (v: Vec3, by: number): Vec3 => [v[0] * by, v[1] * by, v[2] * by]

export class Drops {
  readonly drops: Drop[]
  private readonly random: () => number
  private born = 0

  constructor(random: () => number = Math.random) {
    this.random = random
    // The first one is on its way already, so the opening shows a hit.
    this.drops = Array.from({ length: DROP_COUNT }, (_, i) => {
      const drop = this.birth(0)
      drop.at = scale(drop.velocity, 1.6 - i * 0.7)
      drop.age = GROW - i * 0.6
      return drop
    })
  }

  step(dt: number): void {
    this.drops.forEach((drop, i) => {
      drop.age += dt
      drop.hit.age += dt
      if (drop.age < 0) return
      if (drop.melting !== null) {
        drop.melting += dt
        if (drop.melting > MELT)
          this.drops[i] = { ...this.birth(this.random() * 2.5), hit: drop.hit }
        return
      }
      const [x, y, z] = drop.at
      const [vx, vy, vz] = drop.velocity
      // A slow swirl, so nobody can tell where it will land.
      const bend = 0.5 * dt
      drop.velocity = [vx - vy * bend, vy + vx * bend, vz]
      drop.at = [x + vx * dt, y + vy * dt, z + vz * dt]
      const depth = Math.hypot(...drop.at)
      if (depth + drop.size * 0.7 < WALL) return
      drop.melting = 0
      drop.hit = { at: scale(drop.at, 1 / depth), hue: drop.hue, age: 0 }
    })
  }

  /** x, y, z and radius of each drop. */
  get bodies(): number[] {
    return this.drops.flatMap(({ at, size, age, melting }) => {
      const alive = smooth(clamp01(age / GROW))
      const left = 1 - smooth(clamp01((melting ?? 0) / MELT))
      return [...at, Math.max(1e-3, size * alive * left)]
    })
  }

  /** x, y, z on the wall and seconds since, for each stain. */
  get hits(): number[] {
    return this.drops.flatMap(({ hit }) => [...hit.at, hit.age])
  }

  /** Colour of each drop, then of each stain. */
  get hues(): number[] {
    return [
      ...this.drops.map(({ hue }) => hue),
      ...this.drops.map(({ hit }) => hit.hue),
    ]
  }

  private birth(wait: number): Drop {
    const { random } = this
    const turn = random() * Math.PI * 2
    // Mostly sideways and toward the viewer, where a hit can be seen.
    const z = 0.1 + random() * 0.5
    const flat = Math.sqrt(1 - z * z)
    const speed = 0.2 + random() * 0.14
    const direction: Vec3 = [Math.cos(turn) * flat, Math.sin(turn) * flat, z]
    return {
      at: scale(direction, 0.05),
      velocity: scale(direction, speed),
      size: 0.2 + random() * 0.12,
      // Neighbours are never the same colour: each birth is a step along the palette.
      hue: (1.3 + this.born++ * 1.27) % 3,
      age: -wait,
      melting: null,
      hit: { at: [0, 0, 1], hue: 0, age: LONG_AGO },
    }
  }
}
