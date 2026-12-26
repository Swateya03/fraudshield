import { clsx } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs) {
  return twMerge(clsx(inputs))
}

export function fmtAmount(n, currency = 'INR') {
  if (n == null) return '—'
  const locale = currency === 'INR' ? 'en-IN' : 'en-US'
  return new Intl.NumberFormat(locale, {
    style: 'currency', currency, maximumFractionDigits: 0,
  }).format(n)
}

export function fmtTime(iso) {
  if (!iso) return '—'
  return new Date(iso).toLocaleTimeString('en-IN', {
    hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
  })
}

export function fmtDate(iso) {
  if (!iso) return '—'
  return new Date(iso).toLocaleDateString('en-IN', {
    day: '2-digit', month: 'short', year: 'numeric',
  })
}

export function fmtDateTime(iso) {
  if (!iso) return '—'
  return `${fmtDate(iso)} ${fmtTime(iso)}`
}

const KNOWN_DECISIONS = ['allow', 'review', 'block']

// Case- and whitespace-insensitive. Anything else (missing, misspelt, a new API value) is 'unknown',
// never 'allow': an unrecognised decision must not look like an approved transaction.
export function normalizeDecision(decision) {
  const d = typeof decision === 'string' ? decision.trim().toLowerCase() : ''
  return KNOWN_DECISIONS.includes(d) ? d : 'unknown'
}

export function decisionLabel(decision) {
  return normalizeDecision(decision).toUpperCase()
}

export function decisionClass(decision) {
  return {
    block:   'badge-block',
    review:  'badge-review',
    allow:   'badge-allow',
    unknown: 'badge-unknown',
  }[normalizeDecision(decision)]
}

export function decisionColor(decision) {
  return {
    block:   '#d84040',
    review:  '#c47f12',
    allow:   '#0d9e75',
    unknown: '#64748b',   // neutral slate
  }[normalizeDecision(decision)]
}

export function scoreColor(score) {
  if (score >= 0.85) return '#f87171'
  if (score >= 0.50) return '#fbbf24'
  return '#5de4b4'
}

export function psiStatus(psi) {
  if (psi >= 0.25) return { label: 'DRIFT', color: 'text-block-text' }
  if (psi >= 0.10) return { label: 'WARNING', color: 'text-review-text' }
  return { label: 'STABLE', color: 'text-allow-text' }
}

export function shortId(id) {
  return id ? id.slice(-8) : '—'
}
