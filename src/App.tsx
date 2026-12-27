import { Header } from './components/Header'
import { useRuns } from './lib/hooks'
import { useRoute, type Route } from './lib/router'
import { ComparePage } from './pages/ComparePage'
import { InsidePage } from './pages/InsidePage'
import { LivePage } from './pages/LivePage'
import { OrbPage } from './pages/OrbPage'
import { RunsPage } from './pages/RunsPage'
import { TrainingPage } from './pages/TrainingPage'

const PAGES = [
  { name: 'runs', href: '#/runs', label: 'Runs' },
  { name: 'compare', href: '#/compare', label: 'Comparar' },
  { name: 'live', href: '#/live', label: 'En vivo' },
  { name: 'inside', href: '#/inside', label: 'Por dentro' },
  { name: 'orb', href: '#/orb', label: 'Orbe' },
] as const

export default function App() {
  const route = useRoute()
  if (route.name === 'run')
    return <Training id={route.id} scene={route.scene} />
  return (
    <>
      <Header
        home="#/"
        items={PAGES.map(({ name, href, label }) => ({
          href,
          label,
          current: name === route.name,
        }))}
      />
      <main className="page mx-auto max-w-[1800px] px-gutter">
        {route.name === 'runs' && <RunsPage />}
        {route.name === 'compare' && <ComparePage ids={route.ids} />}
        {route.name === 'orb' && <OrbPage />}
        {route.name === 'live' && <LivePage />}
        {route.name === 'inside' && <InsidePage initial={route.prompt} />}
      </main>
    </>
  )
}

/** The run in the address, or the one that was written last. */
function Training({ id, scene }: Omit<Route & { name: 'run' }, 'name'>) {
  const runs = useRuns(10_000)
  const shown = id ?? (runs.state === 'ready' ? runs.data[0]?.id : null) ?? null
  return <TrainingPage key={shown} id={shown} scene={scene} runs={runs} />
}
