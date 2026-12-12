import { visible } from '../lib/inside'

/**
 * Matrix of weights in [0, 1] (attention, similarity) as an SVG grid: the
 * accent's opacity is the value. Rows and columns are labelled with tokens;
 * `highlight` outlines one row.
 */
export function Heatmap({
  values,
  rows,
  cols,
  label,
  highlight,
  onPick,
  signed = false,
}: {
  values: number[][]
  rows: string[]
  cols: string[]
  label: string
  highlight?: number
  onPick?: (row: number) => void
  /** Values in [-1, 1]: negatives use the danger role. */
  signed?: boolean
}) {
  const n = Math.max(values.length, 1)
  const cell = Math.max(8, Math.min(22, Math.floor(560 / n)))
  const pad = 96
  const w = pad + cols.length * cell
  const h = pad + rows.length * cell
  const short = (s: string) => {
    const v = visible(s)
    return v.length > 12 ? `${v.slice(0, 11)}…` : v
  }
  const font = Math.min(11, cell - 1)
  return (
    <div className="overflow-x-auto">
      <svg
        width={w}
        height={h}
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label={label}
        className="font-mono"
      >
        {cols.map((c, j) => (
          <text
            key={`c${j}`}
            transform={`translate(${pad + j * cell + cell / 2 + font / 3}, ${pad - 6}) rotate(-60)`}
            fontSize={font}
            fill="var(--text-muted)"
          >
            {short(c)}
          </text>
        ))}
        {rows.map((r, i) => (
          <g key={`r${i}`}>
            <text
              x={pad - 6}
              y={pad + i * cell + cell / 2 + font / 3}
              fontSize={font}
              textAnchor="end"
              fill={i === highlight ? 'var(--accent)' : 'var(--text-muted)'}
              className={onPick ? 'cursor-pointer' : undefined}
              onClick={onPick ? () => onPick(i) : undefined}
            >
              {short(r)}
            </text>
            {values[i]?.map((v, j) => (
              <rect
                key={j}
                x={pad + j * cell}
                y={pad + i * cell}
                width={cell - 1}
                height={cell - 1}
                rx={2}
                fill={signed && v < 0 ? 'var(--danger)' : 'var(--accent)'}
                fillOpacity={Math.min(1, Math.abs(v)) * 0.95 + 0.03}
              >
                <title>{`${visible(r)} → ${visible(cols[j] ?? '')}: ${v.toFixed(3)}`}</title>
              </rect>
            ))}
          </g>
        ))}
        {highlight !== undefined && highlight < rows.length && (
          <rect
            x={pad - 1}
            y={pad + highlight * cell - 1}
            width={cols.length * cell + 1}
            height={cell + 1}
            fill="none"
            stroke="var(--text)"
            strokeWidth={1.5}
            rx={3}
          />
        )}
      </svg>
    </div>
  )
}
