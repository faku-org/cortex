import { Chip } from '@wefaber/ui'
import { Activity } from 'lucide-react'
import { navigate, type Route } from '../lib/router'

export function TopBar({ route }: { route: Route }) {
  return (
    <header className="sticky top-0 z-10 border-b border-border bg-bg/90 backdrop-blur">
      <div className="mx-auto flex max-w-[1800px] items-center gap-4 px-gutter py-3">
        <a
          href="#/"
          className="flex items-center gap-2 font-display text-h3 font-semibold"
        >
          <Activity size={18} aria-hidden className="text-accent" />
          cortex
        </a>
        <nav className="flex gap-2" aria-label="Secciones">
          <Chip
            selected={route.name === 'runs' || route.name === 'run'}
            onClick={() => navigate('#/')}
          >
            Runs
          </Chip>
          <Chip
            selected={route.name === 'compare'}
            onClick={() => navigate('#/compare')}
          >
            Comparar
          </Chip>
          <Chip
            selected={route.name === 'live'}
            onClick={() => navigate('#/live')}
          >
            En vivo
          </Chip>
          <Chip
            selected={route.name === 'inside'}
            onClick={() => navigate('#/inside')}
          >
            Por dentro
          </Chip>
        </nav>
      </div>
    </header>
  )
}
