/**
 * Decides what the canvas plays. Near scenes follow the scroll on a spring. When the page goes too far or too fast for
 * that, the orb grows until it is all there is, the scene changes behind it, and it shrinks into its new place.
 */
import { push, Spring } from '../motion/spring'
import { mix } from './blend'
import { LEAD, type Frame, type Orb, type Viewport } from './frame'
import { blendMoods, type Mood } from './moods'

const PACE = 7.4
/** Scenes behind the scroll from which the spring gives up and the orb covers the screen. */
const FAR = 1.25
const SWELL = 8.5
const SHRINK = { rate: 5.2, damping: 0.8 }
/** Grown this much it covers every corner. */
const COVERED = 0.9
/** Its size then, in half diagonals of the screen, and the folds that fit in it. */
const REACH = 1.3
const FOLDS = 2.6
/** The words come back when the orb has this much left to shrink. */
const WORDS_AT = 0.4

interface Ball {
  orb: Orb
  mood: Mood
  detail: number
}

const full = ({ width, height }: Viewport): Orb => ({
  x: width / 2,
  y: height / 2,
  r: (Math.hypot(width, height) / 2) * REACH,
})

/** The scene's orb on its way to being `ball`. The others stay where they are and it goes over them. */
function toward(from: Frame, ball: Ball, t: number): Frame {
  const { orbs, mood, detail, net } = from
  return {
    net,
    orbs: orbs.map((orb, i) =>
      i === LEAD
        ? {
            x: mix(orb.x, ball.orb.x, t),
            y: mix(orb.y, ball.orb.y, t),
            r: Math.max(0, mix(orb.r, ball.orb.r, t)),
          }
        : orb,
    ),
    mood: blendMoods(mood, ball.mood, t),
    detail: mix(detail, ball.detail, t),
  }
}

export class Director {
  /** The scene the canvas is going to. */
  goal: number
  private readonly place: Spring
  /** 1 when the orb is the whole screen. */
  private readonly cover = new Spring(0)
  /** While it grows: the frame it left from. */
  private left: Frame | null = null
  private ball: Ball | null = null

  constructor(scroll: number) {
    this.goal = Math.round(scroll)
    this.place = new Spring(this.goal)
  }

  /** Where the canvas is, in scenes: 1.5 is halfway between the second and the third. */
  get at(): number {
    return this.place.value
  }
  /** The orb is in front of everything, so there is no place for words. */
  get covered(): boolean {
    return this.left !== null || this.cover.value > WORDS_AT
  }
  get arrived(): boolean {
    return (
      !this.left &&
      Math.abs(this.cover.value) < 0.03 &&
      Math.abs(this.at - this.goal) < 0.1
    )
  }

  /** `calm`: the scroll has stopped. `now` draws the current frame, to grow from it. */
  step(
    dt: number,
    target: number,
    calm: boolean,
    viewport: Viewport,
    now: () => Frame,
  ): void {
    const { place, cover } = this
    this.goal = Math.round(target)
    if (!this.left && Math.abs(target - this.at) > FAR) this.grow(now())
    if (this.left) {
      cover.step(dt, SWELL)
      this.ball = { orb: full(viewport), mood: this.left.mood, detail: FOLDS }
      if (cover.value > COVERED && calm) this.change()
      return
    }
    cover.step(dt, SHRINK.rate, SHRINK.damping)
    if (cover.settled(0.0005)) this.ball = null
    place.target = target
    place.step(dt, PACE)
  }

  /** Straight there, with nothing in between. */
  cut(scene: number): void {
    this.goal = scene
    this.place.jump(scene)
    this.cover.jump(0)
    this.left = this.ball = null
  }

  frame(page: Frame): Frame {
    return this.ball
      ? toward(this.left ?? page, this.ball, this.cover.value)
      : page
  }

  private grow(from: Frame): void {
    this.left = from
    this.cover.jump(0)
    this.cover.target = 1
    // It draws itself in before it grows.
    this.cover.velocity = push(1, 0, SWELL)[0]
  }

  /** Behind the orb nobody sees the scene change. It shrinks from exactly the size it had reached. */
  private change(): void {
    const { orbs, mood, detail } = this.frame(this.left!)
    this.ball = { orb: orbs[LEAD]!, mood, detail }
    this.left = null
    this.cover.jump(1)
    this.cover.target = 0
    this.place.jump(this.goal)
  }
}
