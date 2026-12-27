/** Canvases cannot read CSS roles: these give them the colour and the font an element would have. */
import { useSyncExternalStore } from 'react'
import { onThemeChange } from '../theme'

/** The colour of a role such as `--ink`, for the theme on the screen. */
export function colourOf(host: HTMLElement, role: string): string {
  const probe = document.createElement('i')
  probe.style.color = `var(${role})`
  host.append(probe)
  const { color } = getComputedStyle(probe)
  probe.remove()
  return color
}

export const fontOf = (host: HTMLElement) => getComputedStyle(host).fontFamily

let version = 0
const subscribe = (listener: () => void) =>
  onThemeChange(() => {
    version++
    listener()
  })

/** A number that changes with the theme, to draw again. */
export const useTheme = () => useSyncExternalStore(subscribe, () => version)
