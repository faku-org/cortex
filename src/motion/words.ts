/**
 * The words of every scene. All scenes sit on the same place of the screen and go up and down with the scroll, together
 * with the orb: each piece hangs from it by its own spring, so the ones behind arrive a little later.
 */
import { clamp01, push, smooth, Spring } from './spring'

/** What moves as one piece. */
const PARTS = '.stage > :not(.modes), .modes > a'

/** Screens that the words travel from one scene to the next. */
const TRAVEL = 0.6
/** Parts of the way: up to where the words are whole, and from where they are gone. */
const SEEN = { whole: 0.05, gone: 0.44 }
/** The first piece and the last one of a scene, the way they are going. */
const LEADER = 20
const LAST = 12
const INK = { in: 14, out: 18 }
/** Coming in from nothing: how far from, and seconds between one piece and the next. */
const RISE = { distance: 64, rate: 8, link: 0.055, longest: 0.45 }

/** One piece of text with weight: place, size and ink. */
export class Part {
  readonly x = new Spring(0)
  readonly y = new Spring(0)
  readonly size = new Spring(1)
  readonly ink = new Spring(0)
  readonly element: HTMLElement
  private wait = 0
  private rising = false
  private written = ''

  constructor(element: HTMLElement) {
    this.element = element
  }

  /** How much of it shows so many scenes away. */
  inkAt(away: number): number {
    const part = (Math.abs(away) - SEEN.whole) / (SEEN.gone - SEEN.whole)
    return 1 - smooth(clamp01(part))
  }

  /** It appears where the scroll already is. */
  rise(way: number, wait: number): void {
    if (this.ink.value > 0.02) return
    this.wait = wait
    this.rising = true
    this.x.jump(0)
    this.y.jump(way * RISE.distance)
    ;[this.x.velocity, this.y.velocity] = push(0, -this.y.value, RISE.rate, 0.2)
  }

  /** `down`: pixels from its place. `ink`: how much of it shows. */
  step(dt: number, down: number, ink: number, rate: number): void {
    this.wait = ink > 0 ? this.wait - dt : Math.max(this.wait, 0)
    const waiting = this.wait > 0
    this.ink.target = waiting ? 0 : ink
    this.ink.step(dt, ink > this.ink.value ? INK.in : INK.out)
    if (waiting && this.rising) return
    this.x.target = 0
    this.y.target = down
    if (this.y.settled(1)) this.rising = false
    this.travel(dt, this.rising ? RISE.rate : rate)
  }

  /** Without motion it is only there or not. */
  stand(dt: number, ink: number): void {
    this.x.jump(0)
    this.y.jump(0)
    this.ink.target = ink
    this.ink.step(dt, INK.in)
  }

  travel(dt: number, rate: number): void {
    for (const spring of [this.x, this.y, this.size]) spring.step(dt, rate)
  }

  draw(): void {
    const { x, y, size, ink, element } = this
    const place = `translate(${x.value.toFixed(2)}px, ${y.value.toFixed(2)}px) scale(${size.value.toFixed(4)})`
    const next = `${place}|${ink.value.toFixed(3)}`
    if (next === this.written) return
    this.written = next
    element.style.transform = place
    element.style.opacity = ink.value.toFixed(3)
  }

  /** Back to what the style sheet says. */
  free(): void {
    this.element.style.transform = this.element.style.opacity = ''
  }
}

export interface Reading {
  /** Where the page is, in scenes. */
  at: number
  /** Nothing to read now: the orb is the whole screen. */
  veiled: boolean
  /** No motion. */
  calm: boolean
}

export class Words {
  private readonly scenes: Part[][]
  private last = 0
  /** 1 going down the page, -1 going up. */
  private way = 1
  private veiled = true

  constructor(scenes: readonly HTMLElement[]) {
    this.scenes = scenes.map((scene) =>
      Array.from(
        scene.querySelectorAll<HTMLElement>(PARTS),
        (element) => new Part(element),
      ),
    )
  }

  step(dt: number, { at, veiled, calm }: Reading): void {
    if (Math.abs(at - this.last) > 1e-4) this.way = Math.sign(at - this.last)
    this.last = at
    const rises = this.veiled && !veiled && !calm
    this.veiled = veiled
    this.scenes.forEach((parts, scene) => {
      const away = Math.max(-1, Math.min(1, scene - at))
      const link = Math.min(RISE.link, RISE.longest / parts.length)
      parts.forEach((part, i) => {
        const ink = veiled ? 0 : part.inkAt(away)
        const order = this.way > 0 ? i : parts.length - 1 - i
        if (rises && ink > 0) part.rise(this.way, i * link)
        const rate = LEADER + (LAST - LEADER) * (order / parts.length)
        if (calm) part.stand(dt, ink)
        else part.step(dt, away * TRAVEL * innerHeight, ink, rate)
        part.draw()
      })
    })
  }

  free(): void {
    for (const part of this.scenes.flat()) part.free()
  }
}
