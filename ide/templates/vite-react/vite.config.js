import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Bind to 0.0.0.0:5173 so the app is reachable from the host preview port.
export default defineConfig({
  plugins: [react()],
  server: { host: "0.0.0.0", port: 5173 },
});
