/** Sign-in for the UI that webfrontier-server hosts: it forwards /api/auth to this port. */
import { createServer } from "node:http";
import { handleAuth } from "./auth.ts";

createServer((req, res) => void handleAuth(req, res)).listen(7880, "127.0.0.1", () =>
  console.info("Auth server on http://127.0.0.1:7880, for webfrontier-server"),
);
