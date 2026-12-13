import { TopBar } from './components/TopBar'
import { useRoute } from './lib/router'
import { ComparePage } from './pages/ComparePage'
import { InsidePage } from './pages/InsidePage'
import { LivePage } from './pages/LivePage'
import { RunPage } from './pages/RunPage'
import { RunsPage } from './pages/RunsPage'

export default function App() {
  const route = useRoute()
  return (
    <>
      <TopBar route={route} />
      <main className="mx-auto max-w-[1800px] px-gutter py-(--gutter)">
        {route.name === 'runs' && <RunsPage />}
        {route.name === 'run' && <RunPage key={route.id} id={route.id} />}
        {route.name === 'compare' && <ComparePage ids={route.ids} />}
        {route.name === 'live' && <LivePage />}
        {route.name === 'inside' && <InsidePage initial={route.prompt} />}
      </main>
    </>
  )
}
