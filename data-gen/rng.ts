/** PRNG determinístico (mulberry32) sembrado por una clave de texto. */
export interface Rng {
  readonly key: string
  next(): number
  /** Entero en [min, max], ambos incluidos. */
  int(min: number, max: number): number
  pick<T>(items: readonly T[]): T
  shuffle<T>(items: readonly T[]): T[]
  chance(p: number): boolean
  /** Dígitos aleatorios sin cero a la izquierda. */
  digits(n: number): string
  /** Sub-generador independiente y estable para `label`. */
  fork(label: string): Rng
}

export function hash32(s: string): number {
  let h = 0x811c9dc5
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 0x01000193)
  }
  return h >>> 0
}

export function createRng(key: string): Rng {
  let a = hash32(key)
  const next = (): number => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const rng: Rng = {
    key,
    next,
    int: (min, max) => min + Math.floor(next() * (max - min + 1)),
    pick: (items) => items[Math.floor(next() * items.length)] as never,
    shuffle: (items) => {
      const out = [...items]
      for (let i = out.length - 1; i > 0; i--) {
        const j = Math.floor(next() * (i + 1))
        ;[out[i], out[j]] = [out[j]!, out[i]!]
      }
      return out
    },
    chance: (p) => next() < p,
    digits: (n) => {
      let s = String(1 + Math.floor(next() * 9))
      for (let i = 1; i < n; i++) s += String(Math.floor(next() * 10))
      return s
    },
    fork: (label) => createRng(`${key}/${label}`),
  }
  return rng
}
