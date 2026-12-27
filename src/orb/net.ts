/**
 * What the model has learned, inside the glass: one point for every validation that beat all the earlier ones, tied to
 * the two nearest points that were there before it. A point never moves: its place only depends on when it came.
 */
import { Follower } from '../motion/spring'

/** The most that an orb draws. Keep in step with shader.ts, which reads them from here. */
export const NODES = 64
export const TIES = NODES * 2
/** Texels in the row of one orb: its points, then both ends of every cable. */
export const ROW = NODES + TIES * 2

type Vec3 = readonly [number, number, number]

/** 0 at the start of the run and 1 at its end: the heart of the glass and the wall. */
export type Ages = readonly number[]

const HEART = 0.2
const WALL = 0.84
/** Steps of a sequence that fills a square evenly from its first points on. With the golden ratio for both, the points
 * would all fall on one ribbon. */
const [UP, AROUND] = [0.7548776662, 0.569840291]
const SIZE = 0.02
const NEWEST = 0.034
const GROWTH = 3

export function placeOf(index: number, age: number): Vec3 {
  const y = 1 - 2 * ((0.5 + index * UP) % 1)
  const flat = Math.sqrt(1 - y * y)
  const turn = index * AROUND * Math.PI * 2
  // The cube root would give every moment the same volume; this leaves the heart less crowded and still reads as growth.
  const r = HEART + (WALL - HEART) * Math.sqrt(Math.min(1, Math.max(0, age)))
  return [Math.cos(turn) * flat * r, y * r, Math.sin(turn) * flat * r]
}

/** The two nearest earlier points of each point. */
export function tiesOf(
  places: readonly Vec3[],
): [older: number, newer: number][] {
  return places.flatMap(([x, y, z], newer) =>
    places
      .slice(0, newer)
      .map((p, older) => ({
        older,
        away: Math.hypot(p[0] - x, p[1] - y, p[2] - z),
      }))
      .sort((a, b) => a.away - b.away)
      .slice(0, 2)
      .map(({ older }): [number, number] => [older, newer]),
  )
}

export class Net {
  /** Points and cables, ready for the texture. */
  readonly texels = new Float32Array(ROW * 4)
  points = 0
  cables = 0
  /** The texture has to be sent again. */
  changed = true
  private places: Vec3[] = []
  private ties: [number, number][] = []
  /** How grown each point is, 0..1. */
  private readonly grown = Array.from(
    { length: NODES },
    () => new Follower(0, GROWTH),
  )

  /** Points that go away shrink; new ones grow with their cables behind them. */
  show(ages: Ages): void {
    const next = ages.slice(-NODES)
    const first = ages.length - next.length
    // The ones that leave keep their place until they are gone.
    this.places = [
      ...next.map((age, i) => placeOf(first + i, age)),
      ...this.places.slice(next.length),
    ]
    this.ties = tiesOf(this.places)
    this.grown.forEach((grown, i) => (grown.target = i < next.length ? 1 : 0))
    this.changed = true
  }

  /** Without motion they are there or not. */
  jump(): void {
    for (const grown of this.grown) grown.jump()
    this.write()
  }

  step(dt: number): void {
    const moving = this.grown.some(
      ({ value, target }) => Math.abs(value - target) > 0.002,
    )
    if (!moving && !this.changed) return
    for (const grown of this.grown) grown.step(dt)
    this.write()
  }

  private write(): void {
    const { texels, places, ties, grown } = this
    const alive = grown.filter(({ value }) => value > 0.01).length
    const newest = grown.findLastIndex(({ target }) => target === 1)
    this.points = Math.min(places.length, alive)
    places.slice(0, this.points).forEach((place, i) => {
      const size = i === newest ? NEWEST : SIZE
      texels.set([...place, size * grown[i]!.value], i * 4)
    })
    const shown = ties.filter(([, newer]) => newer < this.points)
    this.cables = shown.length
    shown.forEach(([older, newer], i) => {
      const [a, b] = [places[older]!, places[newer]!]
      const reach = grown[newer]!.value
      const tip = a.map((from, axis) => from + (b[axis]! - from) * reach)
      texels.set([...a, 1, ...tip, 1], (NODES + i * 2) * 4)
    })
    this.changed = true
  }
}
