import { useCallback, useEffect, useEffectEvent, useRef } from 'react'
import { SCENES } from '../orb/scenes'
import { createStage, type Showing, type Stage } from '../orb/stage'
import { sceneNow } from './router'

/** The orb behind the page: it follows the address, and shows what the page says. */
export function useStage(showing: Showing, onScene: (index: number) => void) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const page = useRef<HTMLElement>(null)
  const stage = useRef<Stage | null>(null)
  const arrive = useEffectEvent(onScene)

  useEffect(() => {
    const root = page.current!
    stage.current = createStage({
      canvas: canvas.current!,
      sections: [...root.querySelectorAll<HTMLElement>('.scene')],
      name: root.querySelector('h1')!,
      scene: SCENES.indexOf(sceneNow() ?? 'inicio'),
      onScene: (index) => arrive(index),
    })
    const follow = () => {
      const next = sceneNow()
      if (next) stage.current?.goTo(SCENES.indexOf(next))
    }
    window.addEventListener('hashchange', follow)
    return () => {
      window.removeEventListener('hashchange', follow)
      stage.current?.destroy()
    }
  }, [])

  useEffect(() => {
    stage.current?.show(showing)
  })

  const celebrate = useCallback(() => stage.current?.celebrate(), [])
  return { canvas, page, celebrate }
}
