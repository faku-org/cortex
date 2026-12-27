import { describe, expect, test } from 'bun:test'
import { Net, NODES, placeOf, tiesOf } from './net'

const ages = (count: number) =>
  Array.from({ length: count }, (_, i) => i / count)

describe('placeOf', () => {
  test('every point is inside the lit core, further out the later it came', () => {
    for (let i = 0; i < 200; i++) {
      const early = Math.hypot(...placeOf(i, 0.1))
      const late = Math.hypot(...placeOf(i, 1))
      expect(late).toBeGreaterThan(early)
      expect(late).toBeLessThan(0.93)
    }
  })
})

test('the points fill the ball: every eighth of it has some', () => {
  const eighths = Array.from({ length: 40 }, (_, i) =>
    placeOf(i, 1)
      .map((axis) => (axis > 0 ? '+' : '-'))
      .join(''),
  )
  for (const eighth of new Set(eighths))
    expect(eighths.filter((one) => one === eighth).length).toBeGreaterThan(2)
  expect(new Set(eighths).size).toBe(8)
})

describe('tiesOf', () => {
  test('a new point does not change the cables that were there', () => {
    const places = ages(20).map((age, i) => placeOf(i, age))
    const before = tiesOf(places.slice(0, 19))
    expect(tiesOf(places).slice(0, before.length)).toEqual(before)
  })
  test('every point but the first is tied to an earlier one', () => {
    const ties = tiesOf(ages(10).map((age, i) => placeOf(i, age)))
    const tied = new Set(ties.map(([, newer]) => newer))
    expect([...tied].sort((a, b) => a - b)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9])
    expect(ties.every(([older, newer]) => older < newer)).toBe(true)
  })
})

describe('Net', () => {
  test('grows to what it is shown, and shrinks back', () => {
    const net = new Net()
    net.show(ages(12))
    net.step(0.016)
    expect(net.points).toBe(12)
    net.show(ages(3))
    for (let i = 0; i < 400; i++) net.step(0.016)
    expect(net.points).toBe(3)
    expect(net.cables).toBe(3)
  })
  test('a long run keeps the newest that fit', () => {
    const net = new Net()
    net.show(ages(NODES + 30))
    net.jump()
    expect(net.points).toBe(NODES)
  })
  test('rests when nothing changes', () => {
    const net = new Net()
    net.show(ages(4))
    for (let i = 0; i < 600; i++) net.step(0.016)
    net.changed = false
    net.step(0.016)
    expect(net.changed).toBe(false)
  })
})
