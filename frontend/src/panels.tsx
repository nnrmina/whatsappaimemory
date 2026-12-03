import { useRef, type CSSProperties } from 'react'

export type Panels = { sidebar: number; insights: number }
export const limits = { sidebar: [192, 340], insights: [294, 540] } as const

export function panelWidth(size: number, range: readonly [number, number]) {
  return Math.max(range[0], Math.min(range[1], size))
}

export function readPanels(): Panels {
  try {
    const saved = JSON.parse(localStorage.getItem('dashboard-panels') || '{}')
    return {
      sidebar: panelWidth(Number(saved.sidebar) || 244, limits.sidebar),
      insights: panelWidth(Number(saved.insights) || 366, limits.insights),
    }
  } catch {
    return { sidebar: 244, insights: 366 }
  }
}

export function panelStyle(size: Panels) {
  return { '--sidebar': `${size.sidebar}px`, '--insights': `${size.insights}px` } as CSSProperties
}

export function ResizeHandle({ side, size, update }: {
  side: keyof Panels; size: number; update: (size: number) => void
}) {
  const start = useRef({ x: 0, size: 0 })
  const range = limits[side]
  const sign = side === 'sidebar' ? 1 : -1
  return <div className={`resize-handle resize-${side}`} role="separator" tabIndex={0}
    aria-orientation="vertical" aria-label={side === 'sidebar' ? 'Söhbət siyahısının eni' : 'AI panelinin eni'}
    aria-valuemin={range[0]} aria-valuemax={range[1]} aria-valuenow={size}
    onPointerDown={event => {
      if (event.button !== 0) return
      start.current = {x: event.clientX, size}
      event.currentTarget.setPointerCapture(event.pointerId)
    }}
    onPointerMove={event => {
      if (event.currentTarget.hasPointerCapture(event.pointerId)) {
        update(panelWidth(start.current.size + sign * (event.clientX - start.current.x), range))
      }
    }}
    onKeyDown={event => {
      if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(event.key)) return
      event.preventDefault()
      const sizeAfter = event.key === 'Home' ? range[0] : event.key === 'End' ? range[1]
        : size + (event.key === 'ArrowRight' ? sign : -sign) * 16
      update(panelWidth(sizeAfter, range))
    }} />
}
