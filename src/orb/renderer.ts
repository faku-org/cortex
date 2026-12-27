import type { Bodies } from './bodies'
import type { Bridges } from './bridges'
import type { Frame, Viewport } from './frame'
import type { Pulses } from './pulses'
import { FRAGMENT, VERTEX } from './shader'

export type Rgb = readonly [number, number, number]

export interface Paint {
  ground: Rgb
  /** What the ground falls away to at the corners. */
  far: Rgb
  /** 0 by day, 1 by night. */
  night: number
}

/** What changes on its own, apart from the scene. */
export interface Life {
  /** 0..1 per orb. */
  lit: readonly number[]
  presence: number
  bodies: Bodies
  pulses: Pulses
  /** How much each orb has learned, 0..1. */
  learned: readonly number[]
  /** 1 for the orb that trains. */
  training: readonly number[]
  bridges: Bridges
  /** Seconds, for the characters and the grain. */
  time: number
  /** x, y and strength 0..1. */
  pointer: Rgb
  /** Where each ray starts. By default it changes with the time, and the eye averages it. */
  grain?: number
  /** 0 leaves out the cloud: the bare orb of cortex.wefaber.net. */
  cloud?: number
}

export interface Renderer {
  gl: WebGL2RenderingContext
  resize: (viewport: Viewport, scale: number) => void
  setGlyphs: (letters: HTMLCanvasElement) => void
  /** glow: how much light a cut out orb leaves around. */
  draw: (frame: Frame, paint: Paint, life: Life, glow?: number) => void
}

function compile(gl: WebGL2RenderingContext): WebGLProgram {
  const program = gl.createProgram()
  for (const [type, source] of [
    [gl.VERTEX_SHADER, VERTEX],
    [gl.FRAGMENT_SHADER, FRAGMENT],
  ] as const) {
    const shader = gl.createShader(type)!
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    gl.attachShader(program, shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw new Error(`orb shader: ${gl.getProgramInfoLog(program)}`)
  return program
}

/** One triangle that covers the screen. */
function uploadGeometry(gl: WebGL2RenderingContext, program: WebGLProgram) {
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 3, -1, -1, 3]),
    gl.STATIC_DRAW,
  )
  const corner = gl.getAttribLocation(program, 'corner')
  gl.enableVertexAttribArray(corner)
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0)
}

/** The characters' texture, empty until its image is ready. */
function createImage(gl: WebGL2RenderingContext) {
  const { TEXTURE_2D: flat, RGBA: rgba, UNSIGNED_BYTE: bytes } = gl
  const texture = gl.createTexture()
  gl.bindTexture(flat, texture)
  gl.texImage2D(flat, 0, rgba, 1, 1, 0, rgba, bytes, new Uint8Array(4))
  for (const [setting, value] of [
    [gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR],
    [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
    [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
  ] as const)
    gl.texParameteri(flat, setting, value)
  return (image: HTMLCanvasElement) => {
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(flat, texture)
    gl.texImage2D(flat, 0, rgba, rgba, bytes, image)
    gl.generateMipmap(flat)
  }
}

/** Sends values to the shader by the name of their uniform. */
function createUniforms(gl: WebGL2RenderingContext, program: WebGLProgram) {
  const places = new Map<string, WebGLUniformLocation | null>()
  const place = (name: string) => {
    if (!places.has(name))
      places.set(name, gl.getUniformLocation(program, name))
    return places.get(name)!
  }
  const set = (name: string, value: number | readonly number[]) => {
    if (typeof value === 'number') gl.uniform1f(place(name), value)
    else if (value.length === 2) gl.uniform2fv(place(name), value)
    else if (value.length === 4) gl.uniform4fv(place(name), value)
    else gl.uniform3fv(place(name), value)
  }
  const floats = (name: string, values: readonly number[]) =>
    gl.uniform1fv(place(name), values)
  const points = (name: string, values: readonly number[]) =>
    gl.uniform4fv(place(name), values)
  return { place, set, floats, points }
}

/** Null when the browser has no WebGL 2: the page then reads the same, without the orb. */
export function createRenderer(
  canvas: HTMLCanvasElement,
  /** The orb alone on a transparent ground. */
  cut = false,
): Renderer | null {
  const gl = canvas.getContext('webgl2', {
    alpha: cut,
    antialias: false,
    powerPreference: 'low-power',
  })
  if (!gl) return null
  const program = compile(gl)
  gl.useProgram(program)
  uploadGeometry(gl, program)
  gl.uniform1f(gl.getUniformLocation(program, 'uCut'), cut ? 1 : 0)

  const { place, set, floats, points } = createUniforms(gl, program)

  return {
    gl,
    resize({ width, height }, scale) {
      canvas.width = Math.round(width * scale)
      canvas.height = Math.round(height * scale)
      gl.viewport(0, 0, canvas.width, canvas.height)
      set('uSize', [width, height])
      set('uScale', scale)
    },
    setGlyphs: createImage(gl),
    draw({ orbs, mood, detail }, paint, life, glow = 1) {
      const { bodies, bridges, pulses } = life
      set(
        'uOrbs',
        orbs.flatMap(({ x, y, r }) => [x, y, r]),
      )
      floats('uLit', life.lit)
      floats('uTraining', life.training)
      floats('uLearned', life.learned)
      points('uBridges', bridges.texels)
      floats('uStretch', bridges.stretch)
      set('uBeat', bridges.state)
      gl.uniformMatrix3fv(place('uTurns'), true, bodies.turns)
      floats('uFlows', bodies.flows)
      points('uDrops', bodies.drops)
      points('uHits', bodies.hits)
      floats('uHues', bodies.hues)
      points('uWaves', pulses.waves)
      floats('uOwners', pulses.owners)
      floats('uSeeds', pulses.seeds)
      set('uDetail', detail)
      set('uWarp', mood.warp)
      set('uPulse', mood.pulse)
      set('uHue', mood.hue)
      set('uEnergy', mood.energy)
      set('uPresence', life.presence)
      set('uTime', life.time)
      set('uGrain', life.grain ?? life.time * 37)
      set('uCloud', life.cloud ?? 1)
      set('uGlow', glow)
      set('uPointer', life.pointer)
      set('uNight', paint.night)
      set('uGround', paint.ground)
      set('uFar', paint.far)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    },
  }
}
