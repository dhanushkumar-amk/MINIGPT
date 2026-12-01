export function cn(...values: Array<string | undefined | false | null>) { return values.filter(Boolean).join(' ') }

export function formatNumber(value: unknown, digits = 2) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(value)
}

export function formatBytes(value: unknown) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  if (value < 1024) return `${formatNumber(value, 0)} B`
  if (value < 1024 ** 2) return `${formatNumber(value / 1024)} KB`
  return `${formatNumber(value / 1024 ** 2)} MB`
}
