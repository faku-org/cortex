/**
 * Makes the scroll a glide. What the page shows runs ahead of the scroll at the start of each leg, so the first notch
 * already moves everything; and when the visitor stops halfway, it goes on the way they were going. It never pulls back.
 */

/** Seconds without scroll that count as having stopped. */
const STILL = 0.14
/** Parts of a leg: less than this was not meant to go anywhere, and less than SAME is the same place. */
const MEANT = 0.025
const SAME = 0.003

const ahead = (part: number) => 1 - (1 - part) ** 3

export class Glide {
  /** Where the page is going, in scenes. */
  target: number
  /** A finger is on the screen: it decides, also when it stands still. */
  held = false
  /** The last scene the scroll went through. */
  private rest: number
  private last: number
  private still = 0

  constructor(scroll: number) {
    this.last = this.target = scroll
    this.rest = Math.round(scroll)
  }

  /** `direct`: the screen goes exactly with the scroll, as a finger expects. */
  step(dt: number, scroll: number, direct: boolean): void {
    this.still = Math.abs(scroll - this.last) > 1e-4 ? 0 : this.still + dt
    this.last = scroll
    this.rest += Math.trunc(scroll - this.rest)
    const part = scroll - this.rest
    this.target = direct
      ? scroll
      : this.rest + Math.sign(part) * ahead(Math.abs(part))
  }

  get calm(): boolean {
    return this.still > STILL && !this.held
  }

  /** The scene to finish at, once the visitor has stopped between two. */
  get due(): number | null {
    const part = this.last - this.rest
    if (!this.calm || Math.abs(part) < SAME) return null
    return Math.abs(part) > MEANT ? this.rest + Math.sign(part) : this.rest
  }

  settle(scene: number): void {
    this.rest = this.last = this.target = scene
  }
}
