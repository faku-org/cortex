import { Moon, Sun } from 'runeicons-react'
import { toggleTheme } from '../theme'

export interface HeaderItem {
  href: string
  label: string
  current: boolean
}

interface HeaderProps {
  home: string
  /** Inicio already says the name, large. */
  atHome?: boolean
  items: readonly HeaderItem[]
}

/** The same menu for the training scenes and for the other pages. */
export function Header({ home, atHome = false, items }: HeaderProps) {
  return (
    <header className="header" data-at-home={atHome ? '' : undefined}>
      <a className="brand" href={home} aria-label="Cortex, inicio">
        Cortex
      </a>
      <div className="bar">
        <nav aria-label="Secciones">
          {items.map(({ href, label, current }) => (
            <a
              key={label}
              href={href}
              aria-current={current ? 'true' : undefined}
            >
              {label}
            </a>
          ))}
        </nav>
        <button type="button" onClick={toggleTheme}>
          <span className="to-dark">
            <Moon size={20} />
            <span className="sr-only">Pasar a oscuro</span>
          </span>
          <span className="to-light">
            <Sun size={20} />
            <span className="sr-only">Pasar a claro</span>
          </span>
        </button>
      </div>
    </header>
  )
}
