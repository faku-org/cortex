import { CircleDot, CircleSlash } from 'lucide-react'

/** Status is icon + colour + text, never colour alone. */
export function LiveBadge({ live }: { live: boolean }) {
  return live ? (
    <span className="inline-flex items-center gap-1 text-meta text-success">
      <CircleDot size={14} aria-hidden /> en vivo
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 text-meta text-muted">
      <CircleSlash size={14} aria-hidden /> detenido
    </span>
  )
}
