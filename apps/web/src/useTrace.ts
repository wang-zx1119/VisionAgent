import { useEffect, useState } from 'react'
import { taskRoute, type Task, type Trace } from './api'

export function useTrace(task: Task | null, revision = 0) {
  const [trace, setTrace] = useState<{ id: string; events: Trace[] }>({ id: '', events: [] })
  const [reconnecting, setReconnecting] = useState(false)
  const route = task ? taskRoute(task) : null
  const id = task?.id
  useEffect(() => {
    if (!route || !id) return
    setTrace({ id, events: [] })
    const source = new EventSource('/api' + route + '/events')
    setReconnecting(false)
    source.onmessage = ({ data }) => {
      const event = JSON.parse(data) as Trace
      setReconnecting(false)
      setTrace(current => {
        if (current.id !== id) return { id, events: [event] }
        return (current.events.at(-1)?.id ?? 0) >= event.id ? current : { id, events: [...current.events, event] }
      })
    }
    source.addEventListener('done', () => { source.close(); setReconnecting(false) })
    source.onerror = () => setReconnecting(true)
    return () => source.close()
  }, [route, id, revision])
  return { events: trace.id === id ? trace.events : [], reconnecting: Boolean(route && reconnecting) }
}
