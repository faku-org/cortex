/** Several grainy frames of one moment make one clean image. */

/** `sum`: `frames` images added up, premultiplied and with the last row first, as WebGL gives them. */
export function average(
  sum: Uint16Array | Uint32Array,
  frames: number,
  width: number,
  height: number,
): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(width * height * 4)
  for (let y = 0; y < height; y++) {
    let from = (height - 1 - y) * width * 4
    let to = y * width * 4
    for (let x = 0; x < width; x++, from += 4, to += 4) {
      const alpha = sum[from + 3]!
      if (alpha === 0) continue
      // A PNG keeps the colour apart from how much of it there is.
      const whole = 255 / alpha
      out[to] = sum[from]! * whole
      out[to + 1] = sum[from + 1]! * whole
      out[to + 2] = sum[from + 2]! * whole
      out[to + 3] = alpha / frames
    }
  }
  return out
}
