/** Where the page puts things, measured when it changes and not on every frame. */
import { clamp01 } from '../motion/spring'
import type { Orb } from './frame'
import { SCENES, type Scene } from './scenes'

const stageOf = (section: HTMLElement) =>
  section.querySelector<HTMLElement>('.stage')!

type PerScene = Record<Scene, number>
const each = () =>
  Object.fromEntries(SCENES.map((scene) => [scene, 0])) as PerScene

/** How far down the page we are, in scenes: 1.5 is halfway between the second and the third. */
export const scrollPosition = (tops: readonly number[], leg: number): number =>
  tops.slice(1).reduce((sum, top) => sum + clamp01(1 - top / leg), 0)

/** The circle that fits in an element, in its stage. The springs move the element, so this is where it rests. */
function circleIn(stage: HTMLElement, element: HTMLElement): Orb {
  let [x, y] = [element.offsetWidth / 2, element.offsetHeight / 2]
  const r = Math.min(x, y)
  let at: HTMLElement | null = element
  while (at && at !== stage) {
    x += at.offsetLeft
    y += at.offsetTop
    at = at.offsetParent as HTMLElement | null
  }
  return { x, y, r }
}

export class Layout {
  /** Pixels free above the words of each scene; in Inicio, how far down they reach. */
  room = each()
  /** Where the two orbs of Comparar go, by number (see frame.ts). No size: no orb. */
  readonly slots: Orb[] = []
  private readonly sections: readonly HTMLElement[]
  /** Pixels of scroll from one scene to the next. */
  private leg = 1
  /** Pixels of a scene that do not fit on the screen. */
  private readonly over = each()
  private readonly shifted = each()

  constructor(sections: readonly HTMLElement[]) {
    this.sections = sections
  }

  /** Whether a leg takes another length now, so the scroll stands somewhere else. */
  measure(): boolean {
    const before = this.leg
    this.leg = parseFloat(getComputedStyle(this.sections[0]!).paddingBottom)
    this.sections.forEach((section, i) => {
      const scene = SCENES[i]!
      const stage = stageOf(section)
      const over = Math.max(0, stage.offsetHeight - innerHeight)
      this.over[scene] = over
      section.style.setProperty('--over', `${over}px`)
      const words = [...stage.children].filter(
        (child): child is HTMLElement =>
          child instanceof HTMLElement && child.offsetHeight > 0,
      )
      const last = words.at(-1)
      // Nothing to read yet: it is measured again when it has a size.
      if (!last) return
      this.room[scene] =
        scene === 'inicio'
          ? last.offsetTop + last.offsetHeight
          : Math.min(...words.map((word) => word.offsetTop))
      if (scene === 'comparar')
        for (const slot of stage.querySelectorAll<HTMLElement>('.slot'))
          this.slots[Number(slot.dataset.orb)] = circleIn(stage, slot)
    })
    return this.leg !== before
  }

  /** How far down the page we are, in scenes. */
  get scroll(): number {
    return scrollPosition(this.tops, this.leg)
  }
  /** Puts the scroll at a scene, at the end that is nearer. What is on the screen does not jump: it follows. */
  goTo(index: number): void {
    const top = scrollY + this.tops[index]!
    const end = top + this.over[SCENES[index]!]
    scrollTo({ top: scrollY > end ? end : top, behavior: 'instant' })
  }

  /** A scene taller than the screen slides up as it is scrolled, before the next one comes. */
  slide(): void {
    this.tops.forEach((top, i) => {
      const scene = SCENES[i]!
      const shift = Math.min(this.over[scene], Math.max(0, -top))
      if (shift === this.shifted[scene]) return
      this.shifted[scene] = shift
      stageOf(this.sections[i]!).style.translate = `0 ${-shift}px`
    })
  }

  free(): void {
    for (const section of this.sections) {
      section.style.removeProperty('--over')
      stageOf(section).style.translate = ''
    }
  }

  private get tops(): number[] {
    return this.sections.map((s) => s.getBoundingClientRect().top)
  }
}
