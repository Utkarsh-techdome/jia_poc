import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,          // bind 0.0.0.0 so LAN/tunnel clients can reach the dev server
    allowedHosts: true,  // skip Vite 5's Host-header check (needed for LAN IPs and tunnel hostnames)
    proxy: {
      '/ws': {
        target: 'ws://localhost:8000',
        ws: true,
        changeOrigin: true,
      },
    },
  },
})
