/** What the visitor does to the orbs with a pointer: look, click, and pull a lone orb. */
import { Follower } from '../motion/spring'
import { orbAt, type Orb } from './frame'
import type { Pulses } from './pulses'
import type { Tether } from './tether'

/** What a click is really for, when it lands on one of these. */
const CONTROLS = 'a, button, input, label, .plot'
/** A finger on a lone orb is about to scroll, unless it rests this long (ms) within this distance (px). */
const PRESS = 220
const SLIP = 10

export interface World {
  tether: Tether
  pulses: Pulses
  orbs: () => readonly Orb[]
  /** Whether the orb of this scene can be pulled. */
  loose: () => boolean
  /** Without motion there is no wave to send and nothing to pull. */
  calm: () => boolean
}

export class Hands {
  readonly x = new Follower(0, 5)
  readonly y = new Follower(0, 5)
  readonly near = new Follower(0, 4)
  private readonly world: World
  private readonly root = document.documentElement.dataset
  private dragged = false
  private press = 0
  private from = { x: 0, y: 0 }

  /** `grounds`: where a finger can hold something, so the page must wait to know if it scrolls. */
  constructor(
    world: World,
    grounds: readonly HTMLElement[],
    signal: AbortSignal,
  ) {
    this.world = world
    const options = { passive: true, signal }
    window.addEventListener('pointerdown', this.grab, options)
    window.addEventListener('pointermove', this.follow, options)
    window.addEventListener('pointerup', this.release, options)
    window.addEventListener('pointercancel', this.release, options)
    window.addEventListener('blur', this.release, options)
    window.addEventListener('click', this.click, options)
    for (const ground of grounds)
      ground.addEventListener(
        'touchmove',
        (event) => {
          if (this.world.tether.held && event.cancelable) event.preventDefault()
        },
        { passive: false, signal },
      )
    document.documentElement.addEventListener(
      'pointerleave',
      () => (this.near.target = 0),
      options,
    )
  }

  step(dt: number): void {
    for (const follower of [this.x, this.y, this.near]) follower.step(dt)
    // The page went on to another scene with the orb still in the hand.
    if (this.world.tether.held && !this.world.loose()) this.release()
  }

  /** The orb under an event, unless it is over something to use. -1 when there is none. */
  private under({ target, clientX, clientY }: MouseEvent): number {
    if (target instanceof Element && target.closest(CONTROLS)) return -1
    return orbAt(this.world.orbs(), clientX, clientY)
  }

  private readonly grab = (event: PointerEvent) => {
    this.dragged = false
    if (!event.isPrimary || event.button !== 0) return
    const { loose, calm } = this.world
    const orb = this.under(event)
    if (orb < 0 || !loose() || calm()) return
    this.from = { x: event.clientX, y: event.clientY }
    if (event.pointerType === 'mouse') this.pull(orb)
    else this.press = window.setTimeout(() => this.pull(orb), PRESS)
  }

  private pull(orb: number): void {
    const { tether, orbs } = this.world
    tether.grab(orbs()[orb]!.r, this.from.x, this.from.y)
    this.root.over = 'held'
  }

  private readonly release = () => {
    clearTimeout(this.press)
    const { tether } = this.world
    if (!tether.held) return
    this.dragged = tether.release()
    this.root.over = 'hold'
  }

  private readonly click = (event: MouseEvent) => {
    // The end of a drag is not a click.
    if (this.dragged || this.world.calm()) return
    const orb = this.under(event)
    if (orb < 0) return
    const { pulses, orbs } = this.world
    pulses.add(orb, orbs()[orb]!, event.clientX, event.clientY)
  }

  private readonly follow = (event: PointerEvent) => {
    const { tether, loose } = this.world
    const { clientX, clientY } = event
    if (event.isPrimary) {
      tether.drag(clientX, clientY)
      const { x, y } = this.from
      if (Math.hypot(clientX - x, clientY - y) > SLIP) clearTimeout(this.press)
    }
    if (event.pointerType !== 'mouse') return
    const { x, y, near } = this
    x.target = clientX
    y.target = clientY
    // Coming back from outside, it appears under the pointer instead of flying across.
    if (near.value < 0.05) {
      x.jump()
      y.jump()
    }
    near.target = 1
    if (tether.held) return
    if (this.under(event) < 0) delete this.root.over
    else this.root.over = loose() ? 'hold' : 'orb'
  }
}
