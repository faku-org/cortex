/** The orb alone, to look at and to take home as a PNG. The preview and the image come from the same moment. */
import { average } from './average'
import { Bodies } from './bodies'
import { Bridges } from './bridges'
import { read } from './colours'
import { LEAD, ORB_COUNT, type Frame } from './frame'
import { moodOf } from './moods'
import { Pace } from './pace'
import { Pulses } from './pulses'
import { createRenderer, type Life, type Renderer } from './renderer'

export interface Look {
  /** None is the orb of cortex.wefaber.net. */
  cloud: 'none' | 'rest' | 'training'
  /** 0..1 */
  learned: number
  /** The light it leaves around. Without it the orb fills the image. */
  glow: boolean
  /** On its ground instead of on nothing. */
  ground: boolean
}

/** The image measures this, whatever its pixels: what is inside is the same in every size. */
const SIDE = 1000
const RADIUS = { alone: 490, glowing: 350 }
const DETAIL = 1.5
/** Frames in one image. More would not show. */
const FRAMES = 32
/** Seconds between the steps of a training that is not there. */
const STEP = 0.5

const setUp = (canvas: HTMLCanvasElement, pixels: number) => {
  const renderer = createRenderer(canvas, true)
  renderer?.resize({ width: SIDE, height: SIDE, compact: false }, pixels / SIDE)
  return renderer
}

export class Studio {
  look: Look
  playing = true
  private readonly canvas: HTMLCanvasElement
  private readonly renderer: Renderer
  private readonly pace = new Pace()
  private readonly pulses = new Pulses()
  private bodies = new Bodies()
  private bridges = new Bridges()
  private time = 0
  private fed = 0
  private last = performance.now()
  private raf = 0

  private constructor(
    canvas: HTMLCanvasElement,
    renderer: Renderer,
    look: Look,
  ) {
    this.canvas = canvas
    this.renderer = renderer
    this.look = look
    // A run may be training on the same card.
    this.pace.shared = true
    this.shuffle()
    this.raf = requestAnimationFrame(this.tick)
  }

  /** Null when the browser has no WebGL 2. */
  static open(
    canvas: HTMLCanvasElement,
    pixels: number,
    look: Look,
  ): Studio | null {
    const renderer = setUp(canvas, pixels)
    return renderer && new Studio(canvas, renderer, look)
  }

  close(): void {
    cancelAnimationFrame(this.raf)
  }

  /** Another orb: turned another way, with its light somewhere else. */
  shuffle(): void {
    this.bodies = new Bodies()
    this.bridges = new Bridges()
    this.time = Math.random() * 5000
    // It has been alive for a while: the signals are on their way and the drops have left their colour.
    for (let i = 0; i < 180; i++) this.step(1 / 30)
  }

  async png(pixels: number): Promise<Blob> {
    const canvas = document.createElement('canvas')
    const renderer = setUp(canvas, pixels)
    if (!renderer) throw new Error('WebGL 2 no está disponible')
    const { gl } = renderer
    // The browser gives less than it was asked for when the image is too large for the card.
    const [width, height] = [gl.drawingBufferWidth, gl.drawingBufferHeight]
    try {
      if (width !== pixels || height !== pixels)
        throw new Error(`esta placa llega a ${width} px`)
      const sum = new Uint16Array(width * height * 4)
      const one = new Uint8Array(sum.length)
      for (let i = 0; i < FRAMES; i++) {
        this.draw(renderer, i / FRAMES)
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, one)
        for (let k = 0; k < sum.length; k++) sum[k]! += one[k]!
      }
      return await this.save(average(sum, FRAMES, width, height), pixels)
    } finally {
      gl.getExtension('WEBGL_lose_context')?.loseContext()
    }
  }

  private async save(
    data: Uint8ClampedArray<ArrayBuffer>,
    pixels: number,
  ): Promise<Blob> {
    const image = new OffscreenCanvas(pixels, pixels)
    const context = image.getContext('2d')!
    context.putImageData(new ImageData(data, pixels, pixels), 0, 0)
    if (this.look.ground) {
      context.globalCompositeOperation = 'destination-over'
      context.fillStyle = getComputedStyle(this.canvas).backgroundColor
      context.fillRect(0, 0, pixels, pixels)
    }
    return image.convertToBlob({ type: 'image/png' })
  }

  private get frame(): Frame {
    const { cloud, glow, learned } = this.look
    const r = glow ? RADIUS.glowing : RADIUS.alone
    const middle = { x: SIDE / 2, y: SIDE / 2 }
    return {
      orbs: Array.from({ length: ORB_COUNT }, (_, i) => ({
        ...middle,
        r: i === LEAD ? r : 0,
      })),
      mood: moodOf(learned, cloud === 'training'),
      detail: DETAIL,
    }
  }

  private step(dt: number): void {
    const { orbs, mood } = this.frame
    this.time += dt
    this.fed += dt
    if (this.look.cloud === 'training' && this.fed > STEP) {
      this.fed = 0
      this.bridges.feed()
    }
    this.bodies.step(dt, orbs, mood.speed)
    this.bridges.step(dt)
  }

  private draw(renderer: Renderer, grain?: number): void {
    const { look, bodies, bridges, pulses, time } = this
    const each = <T>(value: T) => Array.from({ length: ORB_COUNT }, () => value)
    const life: Life = {
      lit: each(1),
      presence: 1,
      bodies,
      bridges,
      pulses,
      learned: each(look.learned),
      training: each(look.cloud === 'training' ? 1 : 0),
      cloud: look.cloud === 'none' ? 0 : 1,
      time,
      pointer: [0, 0, 0],
      grain,
    }
    renderer.draw(this.frame, read(this.canvas), life, look.glow ? 1 : 0)
  }

  private readonly tick = (now: number) => {
    this.raf = requestAnimationFrame(this.tick)
    if (this.pace.skip(now)) return
    const dt = Math.min(0.05, Math.max(0, now - this.last) / 1000)
    this.last = now
    if (this.playing) this.step(dt)
    this.draw(this.renderer)
  }
}
