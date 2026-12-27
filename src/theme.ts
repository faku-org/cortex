/** The scheme lives in <meta name="color-scheme">; CSS reads it from there (see theme.css). */
export const THEME_KEY = 'color-scheme'
const FOLLOW_SYSTEM = 'light dark'
const CHANGE_EVENT = 'cortex:theme'

const meta = () =>
  document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]')!
const systemDark = () => matchMedia('(prefers-color-scheme: dark)')

function store(value: string | null): void {
  try {
    if (value) localStorage.setItem(THEME_KEY, value)
    else localStorage.removeItem(THEME_KEY)
  } catch {
    // Site data is blocked: the theme still applies to this page.
  }
}

/** Switch to the opposite of what is on screen. Landing back on the system's scheme clears the override. */
export function toggleTheme(): void {
  const system = systemDark().matches ? 'dark' : 'light'
  const pinned = meta().content
  const shown = pinned === FOLLOW_SYSTEM ? system : pinned
  const next = shown === 'dark' ? 'light' : 'dark'
  store(next === system ? null : next)
  meta().content = next === system ? FOLLOW_SYSTEM : next
  window.dispatchEvent(new Event(CHANGE_EVENT))
}

export function onThemeChange(listener: () => void): () => void {
  const { signal, abort } = scoped()
  systemDark().addEventListener('change', listener, { signal })
  window.addEventListener(CHANGE_EVENT, listener, { signal })
  window.addEventListener(
    'storage',
    (event) => {
      if (event.key !== THEME_KEY) return
      meta().content = event.newValue ?? FOLLOW_SYSTEM
      listener()
    },
    { signal },
  )
  return abort
}

function scoped() {
  const controller = new AbortController()
  return { signal: controller.signal, abort: () => controller.abort() }
}
