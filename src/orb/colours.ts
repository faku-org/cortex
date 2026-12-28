/** The three colours the canvas needs. They live in CSS, on the canvas itself, so the theme is in one place. */
import { Follower } from '../motion/spring'
import { onThemeChange } from '../theme'
import type { Paint, Rgb } from './renderer'

function readRgb(colour: string): Rgb {
  const [r = 0, g = 0, b = 0] = (colour.match(/[\d.]+/g) ?? []).map(Number)
  return [r / 255, g / 255, b / 255]
}

const between = (a: Rgb, b: Rgb, t: number): Rgb => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
]

/** The colours an element has now: from its own color-scheme, if it sets one. */
export function read(canvas: HTMLCanvasElement): Paint {
  const style = getComputedStyle(canvas)
  const ground = readRgb(style.backgroundColor)
  return {
    ground,
    far: readRgb(style.outlineColor),
    night: ground[1] < 0.5 ? 1 : 0,
  }
}

export class Colours {
  readonly stop: () => void
  private readonly turn = new Follower(1, 9)
  private from: Paint
  private to: Paint

  constructor(canvas: HTMLCanvasElement, onChange: () => void) {
    this.from = this.to = read(canvas)
    this.stop = onThemeChange(() => {
      this.from = this.now
      this.to = read(canvas)
      this.turn.value = 0
      onChange()
    })
  }

  step(dt: number): void {
    this.turn.step(dt)
  }

  get now(): Paint {
    const { from, to } = this
    const t = this.turn.value
    return {
      ground: between(from.ground, to.ground, t),
      far: between(from.far, to.far, t),
      night: from.night + (to.night - from.night) * t,
    }
  }
}
