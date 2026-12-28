/** The characters of the pulse, in one image: red holds the sharp letter and green its glow. */

/** The image is GRID × GRID cells of 2:3. */
export const GRID = 8
const WIDTH = 64
const HEIGHT = 96
const CHARACTERS =
  'CORTEXabcdefghijklmnopqrstuvwxyz0123456789<>[]{}()/\\|=+-*#%&$@?!'

export async function drawGlyphs(family: string): Promise<HTMLCanvasElement> {
  const font = `58px ${family}`
  await document.fonts.load(font, CHARACTERS)
  const image = document.createElement('canvas')
  image.width = GRID * WIDTH
  image.height = GRID * HEIGHT
  const context = image.getContext('2d')!
  context.fillRect(0, 0, image.width, image.height)
  context.font = font
  context.textAlign = 'center'
  context.textBaseline = 'middle'
  context.globalCompositeOperation = 'lighter'
  const away = image.width * 2
  for (let i = 0; i < GRID * GRID; i++) {
    const letter = CHARACTERS[i % CHARACTERS.length]!
    const x = ((i % GRID) + 0.5) * WIDTH
    const y = (Math.floor(i / GRID) + 0.5) * HEIGHT
    context.save()
    // The glow stays in its own cell, or neighbours would carry a slice of it.
    context.beginPath()
    context.rect(x - WIDTH / 2, y - HEIGHT / 2, WIDTH, HEIGHT)
    context.clip()
    context.fillStyle = 'red'
    context.fillText(letter, x, y)
    // Only the shadow lands inside: the letter that casts it is drawn off the image.
    context.shadowColor = 'lime'
    context.shadowBlur = 16
    context.shadowOffsetX = away
    context.fillText(letter, x - away, y)
    context.fillText(letter, x - away, y)
    context.restore()
  }
  return image
}
