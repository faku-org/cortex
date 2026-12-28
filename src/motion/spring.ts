/** Everything on the page moves with these: values with speed, pulled by a spring. No hand-drawn curves. */
export const clamp01 = (x: number) => Math.min(1, Math.max(0, x))
export const smooth = (x: number) => x * x * (3 - 2 * x)

/** For light and colour, which have no weight: it follows its target at the same speed on any refresh rate. */
export class Follower {
  value: number
  target: number
  private readonly rate: number
  constructor(value: number, rate: number) {
    this.value = value
    this.target = value
    this.rate = rate
  }
  step(dt: number): void {
    this.value += (this.target - this.value) * (1 - Math.exp(-dt * this.rate))
  }
  jump(value = this.target): void {
    this.value = this.target = value
  }
}

/** For anything with weight. It keeps its speed when the target changes, so it can be interrupted at any moment. */
export class Spring {
  value: number
  target: number
  velocity = 0
  constructor(value: number) {
    this.value = this.target = value
  }
  /** Solved exactly, so it is stable at any frame time. Damping 1 never goes past; less than 1 locks in like a click. */
  step(dt: number, rate: number, damping = 1): void {
    const gap = this.value - this.target
    const pull = damping * rate
    const decay = Math.exp(-pull * dt)
    if (damping >= 1) {
      const push = (this.velocity + rate * gap) * dt
      this.velocity = (this.velocity - rate * push) * decay
      this.value = this.target + (gap + push) * decay
      return
    }
    const sway = rate * Math.sqrt(1 - damping * damping)
    const side = (this.velocity + pull * gap) / sway
    const cos = Math.cos(sway * dt)
    const sin = Math.sin(sway * dt)
    this.value = this.target + decay * (gap * cos + side * sin)
    this.velocity =
      decay *
      ((side * sway - gap * pull) * cos - (gap * sway + side * pull) * sin)
  }
  jump(value = this.target): void {
    this.value = this.target = value
    this.velocity = 0
  }
  settled(within: number): boolean {
    return (
      Math.abs(this.value - this.target) < within &&
      Math.abs(this.velocity) < within * 10
    )
  }
}

/** How far a thing steps back before it leaves, and how far its path bends, as parts of the way. */
const BACK = 0.035
const ARC = 0.1

/**
 * The push that starts a move of (dx, dy) on two critically damped springs: a little against the way, which is the
 * anticipation, and a little across it, which bends the path into an arc.
 */
export function push(
  dx: number,
  dy: number,
  rate: number,
  arc = ARC,
): [number, number] {
  // A push v moves a critically damped spring v ÷ (rate × e) at most.
  const kick = rate * Math.E
  return [(-dx * BACK - dy * arc) * kick, (-dy * BACK + dx * arc) * kick]
}
