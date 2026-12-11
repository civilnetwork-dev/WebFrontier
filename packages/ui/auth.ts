/**
 * Hugging Face sign-in (better-auth). There is no database: the session and the access token live
 * in encrypted, httpOnly cookies. The Vite servers mount this at /api/auth; auth-server.ts runs it
 * beside webfrontier-server.
 */
import type { IncomingMessage, ServerResponse } from "node:http";
import { betterAuth } from "better-auth";
import { toNodeHandler } from "better-auth/node";

try {
  process.loadEnvFile(new URL(".env", import.meta.url));
} catch {
  /* no .env: the variables may already be in the environment */
}
const { HUGGINGFACE_CLIENT_ID, HUGGINGFACE_CLIENT_SECRET, BETTER_AUTH_SECRET, BETTER_AUTH_URL } =
  process.env;

const serve =
  HUGGINGFACE_CLIENT_ID && BETTER_AUTH_SECRET
    ? toNodeHandler(
        betterAuth({
          secret: BETTER_AUTH_SECRET,
          baseURL: BETTER_AUTH_URL || {
            allowedHosts: ["localhost:*", "127.0.0.1:*"],
            protocol: "http",
          },
          socialProviders: {
            huggingface: {
              clientId: HUGGINGFACE_CLIENT_ID,
              // A public OAuth app has no secret: PKCE protects the exchange.
              ...(HUGGINGFACE_CLIENT_SECRET && { clientSecret: HUGGINGFACE_CLIENT_SECRET }),
              // Public files need no scope; this one opens the gated models the person may read.
              scope: ["gated-repos"],
            },
          },
        }),
      )
    : undefined;
if (!serve)
  console.warn(
    "Hugging Face sign-in is off: set HUGGINGFACE_CLIENT_ID and BETTER_AUTH_SECRET (see packages/ui/.env.example).",
  );

export async function handleAuth(req: IncomingMessage, res: ServerResponse): Promise<void> {
  if (!serve) {
    res.writeHead(404, { "content-type": "application/json" }).end('{"code":"NOT_CONFIGURED"}');
    return;
  }
  try {
    await serve(req, res);
  } catch (e) {
    // better-auth throws for a host it does not serve; unhandled, that would end the process.
    console.error(e);
    if (!res.headersSent) res.writeHead(400);
    res.end();
  }
}
