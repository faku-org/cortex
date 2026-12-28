/** Holds an orb to its place like a rubber band: it gives way to a hand, less and less, and swings back when let go. */
import { Spring } from '../motion/spring'

/** The most it gives, as part of the orb's radius and in pixels. */
const OF_RADIUS = 0.5
const MOST = 150
/** How much of the first pixel of the hand it follows. */
const SOFT = 0.65
const HELD = 22
const BACK = { rate: 9, damping: 0.4 }
/** Less than this, in pixels, was a click and not a pull. */
const A_CLICK = 6

/** How far it gives to a pull of so many pixels: it gets closer to `limit` and never there. */
export const give = (pull: number, limit: number) =>
  (limit * pull * SOFT) / (limit + pull * SOFT)
/** The pull that holds it so far away. */
const pullFor = (gone: number, limit: number) =>
  (gone * limit) / (SOFT * Math.max(limit - gone, 1))

interface Hold {
  x: number
  y: number
  limit: number
  moved: number
}

export class Tether {
  readonly x = new Spring(0)
  readonly y = new Spring(0)
  private hold: Hold | null = null

  get held(): boolean {
    return this.hold !== null
  }

  grab(radius: number, x: number, y: number): void {
    const limit = Math.min(MOST, radius * OF_RADIUS)
    // Caught while it swings: it stays where it is under the hand.
    const gone = Math.hypot(this.x.value, this.y.value)
    const ratio = gone > 0.5 ? pullFor(gone, limit) / gone : 0
    this.hold = {
      x: x - this.x.value * ratio,
      y: y - this.y.value * ratio,
      limit,
      moved: 0,
    }
    this.pull(x, y)
  }

  drag(x: number, y: number): void {
    if (!this.hold) return
    this.hold.moved = Math.max(this.hold.moved, this.pull(x, y))
  }

  /** Whether it was a pull and not a click. */
  release(): boolean {
    const pulled = this.hold !== null && this.hold.moved > A_CLICK
    this.hold = null
    this.x.target = this.y.target = 0
    return pulled
  }

  step(dt: number): void {
    const { rate, damping } = this.hold ? { rate: HELD, damping: 1 } : BACK
    this.x.step(dt, rate, damping)
    this.y.step(dt, rate, damping)
  }

  private pull(x: number, y: number): number {
    const { hold } = this
    if (!hold) return 0
    const [dx, dy] = [x - hold.x, y - hold.y]
    const far = Math.hypot(dx, dy)
    const part = far > 0 ? give(far, hold.limit) / far : 0
    this.x.target = dx * part
    this.y.target = dy * part
    return far
  }
}
