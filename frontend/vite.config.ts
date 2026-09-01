import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5183,
    // The backend runs on 8020; proxying keeps the frontend origin-clean and avoids CORS
    // surprises when this is later served from anywhere other than the Vite dev server.
    proxy: { "/api": "http://localhost:8020" },
  },
});
