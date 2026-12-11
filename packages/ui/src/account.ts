/**
 * Hugging Face sign-in, through better-auth on the server of this page (auth.ts). The access token
 * stays in memory here; between visits only the server's encrypted cookies hold it.
 */
import { setHfToken } from "@webfrontier/sdk";
import { createAuthClient } from "better-auth/client";
import { createSignal, onSettled } from "solid-js";

const auth = createAuthClient();
const minute = 60_000;

/** Leaves for Hugging Face, which sends the person back to this page. */
async function signIn() {
  const { error } = await auth.signIn.social({
    provider: "huggingface",
    callbackURL: location.pathname,
  });
  if (error) throw new Error(error.message ?? `Sign-in failed (${error.status})`);
}

export function createAccount() {
  /** null when signed out; undefined until known, and where the server offers no sign-in. */
  const [account, setAccount] = createSignal<{ name: string } | null | undefined>(undefined);

  // One request at a time, shared: a refresh token may work only once.
  let token = { until: 0, value: Promise.resolve<string | undefined>(undefined) };
  async function requestToken() {
    const { data, error } = await auth.getAccessToken({ useAccountCookie: true });
    // The session outlived its token (revoked, or past refreshing): requests are anonymous again.
    if (error) setAccount(null);
    else if (data.accessTokenExpiresAt)
      token.until = new Date(data.accessTokenExpiresAt).getTime() - minute;
    return data?.accessToken;
  }
  setHfToken(async () => {
    if (!account()) return undefined;
    if (Date.now() >= token.until) token = { until: Date.now() + minute, value: requestToken() };
    return token.value;
  });

  async function signOut() {
    const { error } = await auth.signOut();
    if (error) throw new Error(error.message ?? `Sign-out failed (${error.status})`);
    token.until = 0;
    setAccount(null);
  }

  async function restore() {
    const { data, error } = await auth.getSession();
    // A static host answers unknown paths with its index page instead of an error.
    const offered = !error && typeof data !== "string";
    setAccount(offered ? data && { name: data.user.name } : undefined);
  }
  onSettled(() => void restore());

  return { account, signIn, signOut };
}
