/** The name is bold, and under the pointer its letters go thin and swing back, like grass under a hand. */
import { clamp01, smooth, Spring } from './spring'

/** In step with .word in styles/training.css. */
const BOLD = 700
const THIN = 180
/** How far the pointer reaches, in sizes of the letters. */
const REACH = 1.5
const SWING = { rate: 12, damping: 0.55 }

export const weightAt = (distance: number, size: number) =>
  BOLD + (THIN - BOLD) * smooth(clamp01(1 - distance / (REACH * size)))

export class Letters {
  private readonly name: HTMLElement
  private readonly letters: { element: HTMLElement; weight: Spring }[]

  constructor(name: HTMLElement) {
    this.name = name
    this.letters = Array.from(
      name.querySelectorAll<HTMLElement>('.letter'),
      (element) => ({ element, weight: new Spring(BOLD) }),
    )
  }

  /** The pointer, or null when it is not there. */
  step(dt: number, pointer: { x: number; y: number } | null): void {
    const box = pointer && this.name.getBoundingClientRect()
    for (const { element, weight } of this.letters) {
      weight.target = BOLD
      if (pointer && box) {
        const x = box.x + element.offsetLeft + element.offsetWidth / 2
        const away = Math.hypot(
          pointer.x - x,
          pointer.y - box.y - box.height / 2,
        )
        weight.target = weightAt(away, box.height)
      }
      if (weight.settled(0.5) && weight.value === weight.target) continue
      weight.step(dt, SWING.rate, SWING.damping)
      if (weight.settled(0.5)) weight.jump()
      element.style.fontWeight = weight.value.toFixed(0)
    }
  }

  free(): void {
    for (const { element } of this.letters) element.style.fontWeight = ''
  }
}
