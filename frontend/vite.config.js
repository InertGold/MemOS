import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/chat": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
      "/memory": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
      "/versions": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
      "/settings": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
      "/health": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
});
