import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// The build lands in ../dist, which docs/dec4/demo/gui/server.py serves. `npm run dev` proxies /api to a running
// server on 8295.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: { outDir: "../dist", emptyOutDir: true, assetsInlineLimit: 0 },
  server: { proxy: { "/api": { target: "http://127.0.0.1:8295", changeOrigin: false } } },
});
