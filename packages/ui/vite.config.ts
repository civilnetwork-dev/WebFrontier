import { type Plugin, type PreviewServer, type ViteDevServer, defineConfig } from "vite";
import solid from "@solidjs/vite-plugin";

// The engines run on shared-memory threads, which need a cross-origin isolated page.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

async function mountAuth({ middlewares }: ViteDevServer | PreviewServer) {
  const { handleAuth } = await import("./auth.ts");
  middlewares.use((req, res, next) =>
    req.url?.startsWith("/api/auth/") ? void handleAuth(req, res) : next(),
  );
}

/** Hugging Face sign-in, on the dev and preview servers. */
const auth: Plugin = {
  name: "huggingface-auth",
  configureServer: mountAuth,
  configurePreviewServer: mountAuth,
};

export default defineConfig({
  plugins: [solid(), auth],
  server: { headers: isolation },
  preview: { headers: isolation },
  build: { target: "esnext" },
  worker: { format: "es" },
});
