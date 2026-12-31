import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// `npm run dev` proxies the API (REST + WebSocket) to the FastAPI service on :8790.
export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss()],
  server: {
    port: 5183,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8790', ws: true, changeOrigin: true },
    },
  },
  build: { chunkSizeWarningLimit: 2000 },
})
