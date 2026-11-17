export function fmtParams(n: unknown): string {
  if (typeof n !== 'number' || !Number.isFinite(n)) return '—'
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`
  return String(n)
}

export const fmtLoss = (v: number) => v.toFixed(3)
export const fmtPpl = (v: number) => (v >= 1000 ? v.toFixed(0) : v.toFixed(1))
export const fmtLr = (v: number) => (v === 0 ? '0' : v.toExponential(1))
export const fmtTps = (v: number) =>
  v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v.toFixed(0)
export const fmtGb = (v: number) => `${v.toFixed(2)} GB`

export function fmtAgo(seconds: number): string {
  if (seconds < 5) return 'ahora'
  if (seconds < 60) return `hace ${Math.floor(seconds)} s`
  if (seconds < 3600) return `hace ${Math.floor(seconds / 60)} min`
  if (seconds < 86400) return `hace ${Math.floor(seconds / 3600)} h`
  return `hace ${Math.floor(seconds / 86400)} d`
}

/** A run counts as live while its last write is this recent (seconds). */
export const LIVE_WINDOW_S = 10

/** Flattens nested config (`train.lr`) into display strings, skipping `run`. */
export function flattenConfig(
  cfg: Record<string, unknown> | null | undefined,
  prefix = '',
): Record<string, string> {
  const out: Record<string, string> = {}
  for (const [k, v] of Object.entries(cfg ?? {})) {
    const key = prefix + k
    if (key === 'run') continue
    if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
      Object.assign(out, flattenConfig(v as Record<string, unknown>, `${key}.`))
    } else {
      out[key] = Array.isArray(v) ? JSON.stringify(v) : String(v)
    }
  }
  return out
}
