import { render } from "@solidjs/web";
import {
  Link,
  Outlet,
  RouterProvider,
  createRootRoute,
  createRoute,
  createRouter,
  useRouterState,
} from "@tanstack/solid-router";
import { Show, createEffect } from "solid-js";
import { AppProvider, useApp } from "./app.tsx";
import { ChatPage } from "./routes/chat.tsx";
import { DownloadsPage } from "./routes/downloads.tsx";
import { ModelsPage } from "./routes/models.tsx";
import { NativePage } from "./routes/native.tsx";
import { StoragePage } from "./routes/storage.tsx";
import { bytes, percent } from "./ui/bits.tsx";
import { IconChat, IconDownload, IconModels, IconNative, IconStorage, Mark } from "./ui/icons.tsx";
import "./styles.css";

function Shell() {
  const app = useApp();
  const running = () => app.downloads.rows.filter((r) => r.status === "running").length;
  const path = useRouterState({ select: (s) => s.location.pathname });

  // View transitions do not move focus: hand it to the new page's heading after navigating.
  createEffect(
    () => path(),
    (_, prev) => {
      if (prev === undefined) return;
      requestAnimationFrame(() =>
        document.querySelector<HTMLElement>("main h1")?.focus({ preventScroll: true }),
      );
    },
  );

  return (
    <div class="shell">
      <nav class="rail" aria-label="Main">
        <Link to="/" class="brand">
          <Mark />
          <span>WebFrontier</span>
        </Link>
        <div class="nav">
          <Link to="/" activeOptions={{ exact: true }}>
            <IconChat />
            <span class="label">Chat</span>
          </Link>
          <Link to="/models">
            <IconModels />
            <span class="label">Models</span>
          </Link>
          <Link to="/downloads">
            <IconDownload />
            <span class="label">Downloads</span>
            <Show when={running()}>
              <span class="count stream num" aria-label={`${running()} running`}>
                {running()}
              </span>
            </Show>
          </Link>
          <Link to="/storage">
            <IconStorage />
            <span class="label">Storage</span>
          </Link>
          <Link to="/native">
            <IconNative />
            <span class="label">Native helper</span>
          </Link>
        </div>
        <div class="rail-foot">
          <div>
            <Show when={app.native()} fallback={<span>Native helper not found</span>}>
              <span class="ready">Native helper online</span>
            </Show>
          </div>
          <Show when={app.storage()}>
            {(s) => (
              <div>
                <span class="mem num">{bytes(s().usage)}</span> stored,{" "}
                {percent(s().usage, s().quota)} of quota
              </div>
            )}
          </Show>
          <Show when={app.hardware()}>
            {(hw) => (
              <div class="num">
                {hw().cores} threads, {hw().gpu ? "WebGPU" : "no WebGPU"}
                <Show when={!hw().crossOriginIsolated}>
                  <span class="route">, not isolated</span>
                </Show>
              </div>
            )}
          </Show>
        </div>
      </nav>
      <main class="main">
        <Outlet />
      </main>
    </div>
  );
}

const root = createRootRoute({ component: Shell });
const routeTree = root.addChildren([
  createRoute({ getParentRoute: () => root, path: "/", component: ChatPage }),
  createRoute({ getParentRoute: () => root, path: "/models", component: ModelsPage }),
  createRoute({ getParentRoute: () => root, path: "/downloads", component: DownloadsPage }),
  createRoute({ getParentRoute: () => root, path: "/storage", component: StoragePage }),
  createRoute({ getParentRoute: () => root, path: "/native", component: NativePage }),
]);

const router = createRouter({ routeTree, defaultViewTransition: true });

declare module "@tanstack/solid-router" {
  interface Register {
    router: typeof router;
  }
}

render(
  () => (
    <AppProvider>
      <RouterProvider router={router} />
    </AppProvider>
  ),
  document.getElementById("app")!,
);
