import { defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

// The engines run on shared-memory threads, which need a cross-origin isolated page.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  plugins: [solid()],
  server: { headers: isolation },
  preview: { headers: isolation },
  build: { target: "esnext" },
  worker: { format: "es" },
});
