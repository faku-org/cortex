import { describe, expect, test } from 'bun:test'
import { BRIDGE_COUNT, Bridges, contactOf } from './bridges'

const signals = (bridges: Bridges) =>
  bridges.texels.filter((_, i) => i % 4 === 3)
const run = (bridges: Bridges, seconds: number) => {
  for (let i = 0; i < seconds * 30; i++) bridges.step(1 / 30)
}

test('the contacts are on the wall and never on top of each other', () => {
  for (let time = 0; time < 120; time += 5) {
    const all = Array.from({ length: BRIDGE_COUNT }, (_, i) =>
      contactOf(i, time),
    )
    all.forEach((a, i) => {
      expect(Math.hypot(...a)).toBeCloseTo(1)
      for (const b of all.slice(i + 1))
        expect(
          Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]),
        ).toBeGreaterThan(0.5)
    })
  }
})

describe('signals', () => {
  test('one step of the trainer moves all of them', () => {
    const bridges = new Bridges()
    const before = signals(bridges)
    bridges.feed()
    bridges.step(0.1)
    signals(bridges).forEach((at, i) => expect(at).not.toBe(before[i]!))
  })

  test('they rest when the trainer stops', () => {
    const bridges = new Bridges()
    bridges.feed()
    run(bridges, 15)
    const before = signals(bridges)
    run(bridges, 1)
    signals(bridges).forEach((at, i) => expect(at).toBeCloseTo(before[i]!, 3))
    expect(bridges.heart).toBeLessThan(0.01)
  })

  test('they pull the contacts, which fall back flat and then rest', () => {
    const bridges = new Bridges()
    const seen: number[] = []
    for (let i = 0; i < 120; i++) {
      bridges.feed()
      bridges.step(1 / 30)
      seen.push(...bridges.stretch)
    }
    expect(Math.max(...seen)).toBeGreaterThan(0.7)
    expect(Math.min(...seen)).toBeLessThan(-0.1)
    expect(Math.max(...seen.map(Math.abs))).toBeLessThan(1.5)
    run(bridges, 15)
    for (const at of bridges.stretch) expect(at).toBeCloseTo(0, 2)
  })

  test('the centre swells when they arrive', () => {
    const bridges = new Bridges()
    let most = 0
    for (let i = 0; i < 90; i++) {
      bridges.feed()
      bridges.step(1 / 30)
      most = Math.max(most, bridges.heart)
    }
    expect(most).toBeGreaterThan(0.4)
    expect(most).toBeLessThanOrEqual(1)
  })
})
