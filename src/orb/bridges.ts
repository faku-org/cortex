/**
 * While a run trains, the wall of the orb is tied to its centre like neurons are: wide, soft contacts on the wall that
 * narrow into a bridge and open again into the centre. Every step of the trainer sends a signal down all of them.
 * They are slime: at rest they lie flat on the wall, a signal on its way pulls them to the centre, and when it gets
 * there they fall back and spread.
 */
import { smooth, Spring } from '../motion/spring'

/** Keep in step with shader.ts, which reads it from here. */
export const BRIDGE_COUNT = 9

type Vec3 = readonly [number, number, number]

/** Signals per second at full push, and how much each bridge differs from the others. */
const SPEED = 0.62
const SPREAD = 0.3
/** The push of one step fades at this rate: with no new steps the signals come to rest. */
const FADE = 0.7
const THROB = 3.2
const FLASH = 1.1
/** How a contact falls back on the wall: past flat, and it wobbles before it rests. */
const SLAP = { rate: 9, damping: 0.3 }
/** How far a contact wanders on the wall. */
const SWAY = 0.16

const GOLDEN = Math.PI * (3 - Math.sqrt(5))

/** Where each bridge touches the wall: even all around, so that some always show from any side. */
export function contactOf(index: number, time = 0): Vec3 {
  const y = 1 - (2 * index + 1) / BRIDGE_COUNT
  const flat = Math.sqrt(1 - y * y)
  const sway = (rate: number, shift: number) =>
    SWAY * Math.sin(time * rate + index * shift)
  const x = Math.cos(index * GOLDEN) * flat + sway(0.31, 2.1)
  const up = y + sway(0.23, 1.3)
  const z = Math.sin(index * GOLDEN) * flat + sway(0.27, 3.7)
  const size = Math.hypot(x, up, z)
  return [x / size, up / size, z / size]
}

export class Bridges {
  /** How hard the last steps push, 0..1. */
  push = 0
  /** The centre swells as signals reach it. */
  heart = 0
  /** The run has just beaten its best. */
  flash = 0
  private time = 0
  /** How far each signal is, from the wall (0) to the centre (1). They start apart. */
  private readonly along = Array.from(
    { length: BRIDGE_COUNT },
    (_, i) => (i * 0.618) % 1,
  )
  private readonly pulled = this.along.map(() => new Spring(0))

  /** The trainer has finished a step. */
  feed(): void {
    this.push = 1
  }

  celebrate(): void {
    this.flash = 1
  }

  step(dt: number): void {
    this.time += dt
    this.push *= Math.exp(-dt * FADE)
    this.heart *= Math.exp(-dt * THROB)
    this.flash *= Math.exp(-dt * FLASH)
    this.along.forEach((along, i) => {
      const own = 1 + SPREAD * Math.sin(i * 2.4)
      const next = along + dt * SPEED * own * this.push
      if (next >= 1) this.heart = Math.min(1, this.heart + 0.45)
      this.along[i] = next % 1
      const pulled = this.pulled[i]!
      pulled.target = this.push * smooth(this.along[i]!)
      pulled.step(dt, SLAP.rate, SLAP.damping)
    })
  }

  /** x, y, z of the contact and how far its signal is: slow at the wall, fast in the bridge. */
  get texels(): number[] {
    return this.along.flatMap((along, i) => [
      ...contactOf(i, this.time),
      smooth(along),
    ])
  }

  /** Per bridge: 1 pulled to the centre, 0 at rest, less than 0 flattened by the fall. */
  get stretch(): number[] {
    return this.pulled.map(({ value }) => value)
  }

  get state(): Vec3 {
    return [this.push, this.heart, this.flash]
  }
}
