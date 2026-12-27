/** What makes each orb its own thing: how it is turned, how its light flows and what drifts inside it. */
import { Drops } from './drops'
import { ORB_COUNT, type Orb } from './frame'

/** Row by row: takes a direction on the screen to the same direction inside the orb. */
type Turn = readonly number[]

const IDENTITY: Turn = [1, 0, 0, 0, 1, 0, 0, 0, 1]
/** More than this in one frame is a jump, not a roll. */
const MOST_PER_FRAME = 0.3

/** Rolls an orb toward (dx, dy), in radians: what faces the viewer moves that way. */
export function tumble(turn: Turn, dx: number, dy: number): Turn {
  const angle = Math.hypot(dx, dy)
  if (angle < 1e-6) return turn
  const [ux, uy] = [dx / angle, dy / angle]
  const c = Math.cos(angle) - 1
  const s = Math.sin(angle)
  const back = [
    [1 + c * ux * ux, c * ux * uy, -s * ux],
    [c * ux * uy, 1 + c * uy * uy, -s * uy],
    [s * ux, s * uy, 1 + c],
  ]
  return turn.map((_, i) => {
    const row = Math.floor(i / 3) * 3
    return back.reduce((sum, line, k) => sum + turn[row + k]! * line[i % 3]!, 0)
  })
}

interface Body {
  turn: Turn
  flow: number
  drops: Drops
  /** Nobody keeps the same time. */
  tempo: number
  /** Radians per second it turns on its own. */
  drift: readonly [number, number]
  last: Orb | null
}

export class Bodies {
  private readonly bodies: Body[]

  constructor(random: () => number = Math.random) {
    this.bodies = Array.from({ length: ORB_COUNT }, () => {
      const way = random() * Math.PI * 2
      const pace = 0.05 + random() * 0.07
      const drops = new Drops(random)
      return {
        turn: tumble(
          tumble(IDENTITY, random() * 6, random() * 6),
          random() * 6,
          -random() * 6,
        ),
        flow: random() * 60,
        drops,
        tempo: 0.7 + random() * 0.6,
        drift: [Math.cos(way) * pace, Math.sin(way) * pace],
        last: null,
      }
    })
  }

  /** Orbs roll as far as they travel, like balls. */
  step(dt: number, orbs: readonly Orb[], speed: number): void {
    this.bodies.forEach((body, i) => {
      const orb = orbs[i]!
      const mine = dt * body.tempo
      body.flow += mine * speed * 0.7
      body.drops.step(mine * (0.4 + 0.6 * speed))
      const from = body.last ?? orb
      const size = Math.max(orb.r, 1)
      let [dx, dy] = [(orb.x - from.x) / size, (orb.y - from.y) / size]
      const angle = Math.hypot(dx, dy)
      if (angle > MOST_PER_FRAME) {
        dx *= MOST_PER_FRAME / angle
        dy *= MOST_PER_FRAME / angle
      }
      const [ax, ay] = body.drift
      body.turn = tumble(body.turn, dx + ax * mine, dy + ay * mine)
      body.last = orb
    })
  }

  get turns(): number[] {
    return this.bodies.flatMap(({ turn }) => turn)
  }
  get flows(): number[] {
    return this.bodies.map(({ flow }) => flow)
  }
  get drops(): number[] {
    return this.bodies.flatMap(({ drops }) => drops.bodies)
  }
  get hits(): number[] {
    return this.bodies.flatMap(({ drops }) => drops.hits)
  }
  /** Drop colours of every orb, then stain colours of every orb. */
  get hues(): number[] {
    const each = this.bodies.map(({ drops }) => drops.hues)
    const half = each[0]!.length / 2
    return [
      ...each.flatMap((hues) => hues.slice(0, half)),
      ...each.flatMap((hues) => hues.slice(half)),
    ]
  }
}
