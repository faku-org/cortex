/** A click on an orb sends a wave of characters around it, like the shield around Ether. */
import type { Orb } from './frame'

/** Several can cross each other. Older ones give way. */
export const PULSE_COUNT = 3
/** Seconds a wave lives. */
export const PULSE_LIFE = 3.4

interface Pulse {
  orb: number
  from: readonly [number, number, number]
  age: number
  /** Every wave has its own colours. */
  seed: number
}

export class Pulses {
  private readonly pulses: Pulse[] = Array.from(
    { length: PULSE_COUNT },
    () => ({
      orb: -1,
      from: [0, 0, 1],
      age: PULSE_LIFE,
      seed: 0,
    }),
  )
  private next = 0

  /** From the point of the sphere under (x, y). */
  add(index: number, orb: Orb, x: number, y: number): void {
    const [dx, dy] = [(x - orb.x) / orb.r, (y - orb.y) / orb.r]
    const dz = Math.sqrt(Math.max(0, 1 - dx * dx - dy * dy))
    const seed = Math.random() * 100
    this.pulses[this.next] = { orb: index, from: [dx, dy, dz], age: 0, seed }
    this.next = (this.next + 1) % PULSE_COUNT
  }
  step(dt: number): void {
    for (const pulse of this.pulses)
      pulse.age = Math.min(PULSE_LIFE, pulse.age + dt)
  }
  /** x, y, z on the sphere and seconds since. */
  get waves(): number[] {
    return this.pulses.flatMap(({ from, age }) => [...from, age])
  }
  get seeds(): number[] {
    return this.pulses.map(({ seed }) => seed)
  }
  get owners(): number[] {
    return this.pulses.map(({ orb }) => orb)
  }
}
