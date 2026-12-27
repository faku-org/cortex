/** Large numbers, memory and time, short enough for a label. */
import { decimals, whole } from './numbers'

const one = decimals(1)
const two = decimals(2)

/** 474 M, 3,2 k. */
export function large(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  if (value >= 1e9) return `${two(value / 1e9)} mil M`
  if (value >= 1e8) return `${whole(value / 1e6)} M`
  if (value >= 1e6) return `${one(value / 1e6)} M`
  return value >= 1e4 ? `${one(value / 1e3)} k` : whole(value)
}

export const gigabytes = (mebibytes: number | null) =>
  one(mebibytes === null ? null : mebibytes / 1024)

/** 3 h 59 min, 12 min, 40 s. */
export function span(seconds: number | null): string {
  if (seconds === null) return '—'
  if (seconds < 60) return `${Math.round(seconds)} s`
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `${minutes} min`
  const rest = minutes % 60
  return `${Math.floor(minutes / 60)} h${rest ? ` ${rest} min` : ''}`
}
