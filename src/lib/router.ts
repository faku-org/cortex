import { useSyncExternalStore } from 'react'

export type Route =
  | { name: 'runs' }
  | { name: 'run'; id: string }
  | { name: 'compare'; ids: string[] }
  | { name: 'live' }
  | { name: 'inside'; prompt: string }

function subscribe(cb: () => void) {
  window.addEventListener('hashchange', cb)
  return () => window.removeEventListener('hashchange', cb)
}

const getHash = () => window.location.hash

export function parseRoute(hash: string): Route {
  const parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean)
  if (parts[0] === 'run' && parts[1]) {
    return { name: 'run', id: decodeURIComponent(parts[1]) }
  }
  if (parts[0] === 'live') return { name: 'live' }
  if (parts[0] === 'inside')
    return {
      name: 'inside',
      prompt: decodeURIComponent(parts.slice(1).join('/')),
    }
  if (parts[0] === 'compare') {
    const ids = (parts[1] ?? '')
      .split(',')
      .filter(Boolean)
      .map(decodeURIComponent)
    return { name: 'compare', ids }
  }
  return { name: 'runs' }
}

export const hrefRun = (id: string) => `#/run/${encodeURIComponent(id)}`
export const hrefInside = (prompt: string) =>
  `#/inside/${encodeURIComponent(prompt)}`
export const hrefCompare = (ids: string[]) =>
  `#/compare/${ids.map(encodeURIComponent).join(',')}`

export function useRoute(): Route {
  const hash = useSyncExternalStore(subscribe, getHash)
  return parseRoute(hash)
}

export function navigate(hash: string) {
  window.location.hash = hash
}
