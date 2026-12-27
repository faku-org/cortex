/** The numbers of the training page, written as in Uruguay. */
const format = (options: Intl.NumberFormatOptions) => {
  const { format: write } = new Intl.NumberFormat('es-UY', options)
  return (value: number | null | undefined) =>
    value === null || value === undefined || !Number.isFinite(value)
      ? '—'
      : write(value)
}
export const decimals = (digits: number) =>
  format({ minimumFractionDigits: digits, maximumFractionDigits: digits })

export const whole = decimals(0)
export const loss = decimals(3)
/** Late in a run an improvement is smaller than a thousandth. */
export const fineLoss = decimals(4)
export const percent = format({ style: 'percent', maximumFractionDigits: 0 })

const two = decimals(2)

export const perplexity = (value: number | null | undefined) =>
  (value ?? 0) >= 100 ? whole(value) : two(value)

/** 6 × 10⁻⁴ as 0,0006. */
export const rate = format({ maximumSignificantDigits: 2 })
