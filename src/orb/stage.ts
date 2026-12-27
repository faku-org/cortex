/** Runs the page: one clock moves the orbs, the net inside them and the words. */
import { Glide } from '../motion/glide'
import { Letters } from '../motion/letters'
import { Follower } from '../motion/spring'
import { Words } from '../motion/words'
import { Bodies } from './bodies'
import { Bridges } from './bridges'
import { Colours } from './colours'
import { Director } from './director'
import { LEAD, ORB_COUNT, type Frame, type Viewport } from './frame'
import { drawGlyphs } from './glyphs'
import { Hands } from './hands'
import { Layout } from './layout'
import { blendMoods, moodOf, type Mood } from './moods'
import { Net, type Ages } from './net'
import { Pace } from './pace'
import { Pulses } from './pulses'
import { createRenderer, type Renderer } from './renderer'
import {
  COMPACT_QUERY,
  pageFrame,
  SCENES,
  type Play,
  type Scene,
} from './scenes'
import { Tether } from './tether'

/** Scenes with one whole orb and nothing over it. */
const LOOSE: readonly Scene[] = ['inicio', 'maquina']

/** What the canvas shows of the runs. Rival first, then the run on the page (see frame.ts). */
export interface Showing {
  /** When each improvement came, 0..1 of the training. */
  ages: readonly [rival: Ages, run: Ages]
  /** How bright each orb is, 0..1. */
  lit: readonly [rival: number, run: number]
  learned: number
  progress: number
  /** The last step of the trainer. */
  step: number
  live: boolean
}

export interface Stage {
  show: (showing: Showing) => void
  /** The run has just beaten its best: a wave of characters goes around its orb. */
  celebrate: () => void
  goTo: (scene: number) => void
  destroy: () => void
}

interface Options {
  canvas: HTMLCanvasElement
  /** One element per scene, in order. */
  sections: readonly HTMLElement[]
  name: HTMLElement
  /** The scene to open at. */
  scene: number
  onScene: (index: number) => void
}

const EMPTY: Showing = {
  ages: [[], []],
  lit: [1, 1],
  learned: 0,
  progress: 0,
  step: 0,
  live: false,
}

class OrbStage implements Stage {
  private readonly options: Options
  private readonly renderer: Renderer
  private readonly abort = new AbortController()
  private readonly reduced = matchMedia('(prefers-reduced-motion: reduce)')
  private readonly compact = matchMedia(COMPACT_QUERY)
  private readonly pace = new Pace()
  private readonly layout: Layout
  private readonly glide: Glide
  private readonly director: Director
  private readonly words: Words
  private readonly letters: Letters
  private readonly hands: Hands
  private readonly colours: Colours
  private readonly bodies = new Bodies()
  private readonly bridges = new Bridges()
  private readonly pulses = new Pulses()
  private readonly nets = Array.from({ length: ORB_COUNT }, () => new Net())
  private readonly lit = Array.from(
    { length: ORB_COUNT },
    () => new Follower(1, 8),
  )
  /** The bridges are there while the run trains. */
  private readonly training = new Follower(0, 2)
  private readonly tether = new Tether()
  private readonly presence = new Follower(1, 14)
  private readonly progress = new Follower(0, 2.5)
  private readonly change = new Follower(1, 3)
  private moods: { from: Mood; to: Mood }
  private showing = EMPTY
  private viewport: Viewport = { width: 1, height: 1, compact: false }
  /** What is on the canvas now. */
  private shown: Frame
  private goal = -1
  /** The scene whose words can be used. -1 for none. */
  private on = -1
  private time = 0
  private lastFrame = performance.now()
  private raf = 0

  constructor(options: Options, renderer: Renderer) {
    this.options = options
    this.renderer = renderer
    const { signal } = this.abort
    const { sections, canvas } = options
    const mood = moodOf(0, false)
    this.moods = { from: mood, to: mood }
    // From here on the scenes share one screen (styles/motion.css). Without the canvas they stay a plain document.
    document.documentElement.dataset.pinned = ''
    this.layout = new Layout(sections)
    this.words = new Words(sections)
    this.letters = new Letters(options.name)
    this.colours = new Colours(canvas, () => this.pace.wake())
    this.fit()
    this.layout.goTo(options.scene)
    this.glide = new Glide(this.layout.scroll)
    this.director = new Director(this.layout.scroll)
    this.shown = this.frame()
    this.hands = new Hands(
      {
        pulses: this.pulses,
        tether: this.tether,
        orbs: () => this.shown.orbs,
        loose: () => this.loose,
        calm: () => this.reduced.matches,
      },
      sections,
      signal,
    )
    this.listen()
    void drawGlyphs(getComputedStyle(canvas).fontFamily).then((letters) => {
      if (!signal.aborted) renderer.setGlyphs(letters)
    })
    document.documentElement.dataset.orb = ''
    this.raf = requestAnimationFrame(this.tick)
  }

  show(showing: Showing): void {
    const before = this.showing
    this.showing = showing
    if (showing.learned !== before.learned || showing.live !== before.live) {
      this.moods = {
        from: this.mood,
        to: moodOf(showing.learned, showing.live),
      }
      this.change.value = 0
    }
    this.nets.forEach((net, i) => {
      const ages = showing.ages[i]!
      const old = before.ages[i]!
      if (ages.length === old.length && ages.every((age, k) => age === old[k]))
        return
      net.show(ages)
      if (this.reduced.matches) net.jump()
    })
    this.lit.forEach((lit, i) => (lit.target = showing.lit[i]!))
    this.progress.target = showing.progress
    this.training.target = showing.live ? 1 : 0
    if (showing.step !== before.step) this.bridges.feed()
    if (showing.live !== before.live) {
      this.pace.shared = showing.live
      this.resize()
    }
  }

  celebrate(): void {
    const orb = this.shown.orbs[LEAD]!
    if (this.reduced.matches || orb.r < 1) return
    this.bridges.celebrate()
    // From the part of the orb that is on the screen.
    const y = Math.min(this.viewport.height * 0.9, Math.max(40, orb.y))
    this.pulses.add(LEAD, orb, orb.x, y)
  }

  goTo(scene: number): void {
    this.layout.goTo(scene)
    this.pace.wake()
  }

  destroy(): void {
    this.abort.abort()
    this.colours.stop()
    cancelAnimationFrame(this.raf)
    this.words.free()
    this.letters.free()
    this.layout.free()
    const { dataset } = document.documentElement
    delete dataset.pinned
    delete dataset.orb
    delete dataset.over
  }

  private get mood(): Mood {
    return blendMoods(this.moods.from, this.moods.to, this.change.value)
  }

  private get loose(): boolean {
    const { arrived, goal } = this.director
    return arrived && LOOSE.includes(SCENES[goal]!)
  }

  private listen(): void {
    const options = { passive: true, signal: this.abort.signal }
    for (const type of [
      'wheel',
      'touchmove',
      'pointerdown',
      'keydown',
      'scroll',
      'pointermove',
    ])
      window.addEventListener(type, () => this.pace.wake(), options)
    const touch = ({ touches }: TouchEvent) => {
      this.glide.held = touches.length > 0
    }
    for (const type of ['touchstart', 'touchend', 'touchcancel'] as const)
      window.addEventListener(type, touch, options)
    window.addEventListener('resize', this.resize, options)
    document.addEventListener('focusin', this.focus, options)
    // The numbers change while the page is open, and the words' own sizes once their font is in.
    const sizes = new ResizeObserver(this.resize)
    for (const section of this.options.sections)
      for (const element of section.querySelectorAll('.stage, .stage > *'))
        sizes.observe(element)
    options.signal.addEventListener('abort', () => sizes.disconnect())
  }

  /** The keyboard reached something in another scene: go there. */
  private readonly focus = ({ target }: FocusEvent) => {
    const scene = (target as Element).closest<HTMLElement>('.scene')
    const index = scene ? this.options.sections.indexOf(scene) : -1
    if (index >= 0 && index !== this.director.goal) this.layout.goTo(index)
  }

  private readonly resize = () => {
    if (this.abort.signal.aborted) return
    // Another size is another length of page: stay in the same scene.
    if (this.fit()) this.layout.goTo(this.director.goal)
  }

  private fit(): boolean {
    const { clientWidth: width, clientHeight: height } = this.options.canvas
    const { scale } = this.pace
    const { viewport } = this
    const { canvas } = this.options
    const same =
      viewport.width === width &&
      viewport.height === height &&
      canvas.width === Math.round(width * scale)
    this.viewport = { width, height, compact: this.compact.matches }
    // Setting the size of a canvas clears it, even to the size it has.
    if (!same) this.renderer.resize(this.viewport, scale)
    return this.layout.measure()
  }

  /** With reduced motion nothing travels: the orb fades out, changes scene and fades back in. */
  private followScroll(dt: number): void {
    const { director, layout, glide, viewport } = this
    // Upright screens have the browser's own snap, which knows about fingers.
    glide.step(dt, layout.scroll, viewport.compact)
    const { due } = glide
    if (due !== null && !viewport.compact) {
      layout.goTo(due)
      glide.settle(due)
    }
    if (this.reduced.matches) {
      const nearest = Math.round(glide.target)
      this.presence.target = nearest === director.goal ? 1 : 0
      if (this.presence.value < 0.05) director.cut(nearest)
    } else {
      this.presence.target = 1
      director.step(dt, glide.target, glide.calm, viewport, () => this.shown)
    }
    this.presence.step(dt)
  }

  /** The page hears about the scene, and only its words can be used. */
  private announce(): void {
    const { goal, covered } = this.director
    const { sections, onScene } = this.options
    if (goal !== this.goal) {
      this.goal = goal
      onScene(goal)
    }
    const on = covered ? -1 : goal
    if (on === this.on) return
    this.on = on
    sections.forEach(({ dataset }, i) => {
      if (i === on) dataset.on = ''
      else delete dataset.on
    })
  }

  private step(dt: number): void {
    const { director, hands, reduced } = this
    this.followScroll(dt)
    this.announce()
    this.layout.slide()
    this.words.step(dt, {
      at: director.at,
      veiled: director.covered,
      calm: reduced.matches,
    })
    const touched = this.on === 0 && hands.near.target > 0 && !reduced.matches
    this.letters.step(
      dt,
      touched ? { x: hands.x.target, y: hands.y.target } : null,
    )
    this.pulses.step(dt)
    hands.step(dt)
    this.tether.step(dt)
    this.colours.step(dt)
    this.change.step(dt)
    this.progress.step(dt)
    this.training.step(dt)
    if (reduced.matches) {
      this.progress.jump()
      this.training.jump()
    }
    for (const net of this.nets) net.step(dt)
    for (const lit of this.lit) lit.step(dt)
  }

  private get play(): Play {
    return {
      mood: this.mood,
      progress: this.progress.value,
      training: this.training.value,
      room: this.layout.room,
      slots: this.layout.slots,
    }
  }

  private frame(): Frame {
    const page = pageFrame(this.director.at, this.viewport, this.play)
    const frame = this.director.frame(page)
    const { x, y } = this.tether
    return {
      ...frame,
      orbs: frame.orbs.map((orb) => ({
        x: orb.x + x.value,
        y: orb.y + y.value,
        r: orb.r,
      })),
    }
  }

  /** 1 in Comparar, 0 in any other scene. */
  private get comparing(): number {
    const away = Math.abs(this.director.at - SCENES.indexOf('comparar'))
    return Math.max(0, 1 - away)
  }

  private draw(): void {
    // Which orb is brighter only means something when there are two.
    const { comparing, hands } = this
    this.renderer.draw(this.shown, this.colours.now, {
      lit: this.lit.map(({ value }) => 1 + (value - 1) * comparing),
      presence: this.presence.value,
      bodies: this.bodies,
      pulses: this.pulses,
      nets: this.nets,
      training: this.nets.map((_, i) => (i === LEAD ? this.training.value : 0)),
      bridges: this.bridges,
      time: this.time,
      pointer: [
        hands.x.value,
        hands.y.value,
        this.reduced.matches ? 0 : hands.near.value,
      ],
    })
  }

  private readonly tick = (now: number) => {
    this.raf = requestAnimationFrame(this.tick)
    if (this.pace.skip(now)) return
    const elapsed = Math.max(0, now - this.lastFrame)
    this.lastFrame = now
    const dt = Math.min(0.05, elapsed / 1000)
    this.step(dt)
    this.shown = this.frame()
    if (!this.reduced.matches) {
      this.time += dt
      this.bodies.step(dt, this.shown.orbs, this.shown.mood.speed)
      this.bridges.step(dt)
    }
    this.draw()
    if (this.pace.tooSlow(elapsed, now)) this.resize()
  }
}

/** Null when the browser has no WebGL 2: the page is then a plain document, one scene under the other. */
export function createStage(options: Options): Stage | null {
  const renderer = createRenderer(options.canvas)
  return renderer && new OrbStage(options, renderer)
}
