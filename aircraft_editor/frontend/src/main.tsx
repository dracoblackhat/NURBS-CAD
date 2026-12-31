import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import './index.css'
import { view } from './components/Viewport'
import { useEditor } from './state/store'
import { stationLoop } from './geometry/profiles'

// handle for browser automation and console debugging
;(window as unknown as Record<string, unknown>).__aircraftEditor = { useEditor, view, stationLoop }

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
