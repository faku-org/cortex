import { useSyncExternalStore } from 'react'
import { SCENES, type Scene } from '../orb/scenes'

/** `id` null: the newest run. */
export type Route =
  | { name: 'run'; id: string | null; scene: Scene }
  | { name: 'runs' }
  | { name: 'compare'; ids: string[] }
  | { name: 'live' }
  | { name: 'orb' }
  | { name: 'inside'; prompt: string }

function subscribe(cb: () => void) {
  window.addEventListener('hashchange', cb)
  return () => window.removeEventListener('hashchange', cb)
}

const getHash = () => window.location.hash

export function parseRoute(hash: string): Route {
  const parts = hash.replace(/^#\/?/, '').split('/').filter(Boolean)
  if (parts[0] === 'run' && parts[1]) {
    const scene = SCENES.find((name) => name === parts[2]) ?? 'inicio'
    return { name: 'run', id: decodeURIComponent(parts[1]), scene }
  }
  if (parts[0] === 'runs') return { name: 'runs' }
  if (parts[0] === 'orb') return { name: 'orb' }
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
  return { name: 'run', id: null, scene: 'inicio' }
}

export const hrefRun = (id: string | null, scene: Scene = 'inicio') =>
  id === null
    ? '#/'
    : `#/run/${encodeURIComponent(id)}${scene === 'inicio' ? '' : `/${scene}`}`

/** The scene in the address now, which may be newer than what React has. */
export function sceneNow(): Scene | null {
  const route = parseRoute(getHash())
  return route.name === 'run' ? route.scene : null
}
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
