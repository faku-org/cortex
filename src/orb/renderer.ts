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
}

export interface Renderer {
  resize: (viewport: Viewport, scale: number) => void
  setGlyphs: (letters: HTMLCanvasElement) => void
  draw: (frame: Frame, paint: Paint, life: Life) => void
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

/** Null when the browser has no WebGL 2: the page then reads the same, without the orb. */
export function createRenderer(canvas: HTMLCanvasElement): Renderer | null {
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    powerPreference: 'low-power',
  })
  if (!gl) return null
  const program = compile(gl)
  gl.useProgram(program)
  uploadGeometry(gl, program)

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

  return {
    resize({ width, height }, scale) {
      canvas.width = Math.round(width * scale)
      canvas.height = Math.round(height * scale)
      gl.viewport(0, 0, canvas.width, canvas.height)
      set('uSize', [width, height])
      set('uScale', scale)
    },
    setGlyphs: createImage(gl),
    draw({ orbs, mood, detail }, paint, life) {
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
      set('uPointer', life.pointer)
      set('uNight', paint.night)
      set('uGround', paint.ground)
      set('uFar', paint.far)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    },
  }
}
