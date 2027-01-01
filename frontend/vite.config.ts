import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          react_vendor: ["react", "react-dom", "react-router-dom", "@tanstack/react-query"],
          charts_vendor: ["recharts"],
          maps_vendor: ["leaflet", "react-leaflet"],
        },
      },
    },
  },
});
