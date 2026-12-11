// Keep the browser's download manager while tracking the streamed bytes in the page.
const transfers = new Map();
self.addEventListener("message", (event) => {
  const port = event.ports[0];
  if (!port || new URL(event.source.url).origin !== self.location.origin) return;
  const path = new URL(crypto.randomUUID(), self.registration.scope).href;
  const controller = new AbortController();
  const { url, headers, size, name } = event.data;
  event.waitUntil(
    new Promise((resolve) => {
      const finish = (message) => {
        clearTimeout(timer);
        transfers.delete(path);
        port.postMessage(message);
        port.close();
        resolve();
      };
      const timer = setTimeout(
        () => finish({ error: "Browser did not start the download" }),
        30000,
      );
      port.addEventListener("message", () => {
        controller.abort();
        finish({ error: "Download stopped" });
      });
      // Unlike the onmessage setter, addEventListener does not start the port.
      port.start();
      transfers.set(path, async () => {
        clearTimeout(timer);
        try {
          let response = await fetch(url, { headers, signal: controller.signal });
          // A revoked sign-in is refused even for public files, which need none.
          if (response.status === 401) response = await fetch(url, { signal: controller.signal });
          if (!response.ok || !response.body)
            throw new Error("Download failed (HTTP " + response.status + ")");
          const reader = response.body.getReader();
          let bytes = 0;
          let last = 0;
          const body = new ReadableStream({
            async pull(stream) {
              try {
                const part = await reader.read();
                if (part.done) {
                  if (bytes !== size) throw new Error("Incomplete file");
                  stream.close();
                  finish({ done: true });
                  return;
                }
                bytes += part.value.length;
                if (bytes > size) throw new Error("File exceeds its listed size");
                stream.enqueue(part.value);
                if (performance.now() - last >= 200) {
                  port.postMessage({ bytes });
                  last = performance.now();
                }
              } catch (err) {
                controller.abort();
                stream.error(err);
                finish({ error: String(err) });
              }
            },
            cancel() {
              controller.abort();
              finish({ error: "Browser cancelled the download" });
            },
          });
          return new Response(body, {
            headers: {
              "Content-Type": "application/octet-stream",
              "Content-Length": String(size),
              "Content-Disposition":
                "attachment; filename*=UTF-8''" +
                encodeURIComponent(name.replaceAll("/", "_")).replaceAll("'", "%27"),
            },
          });
        } catch (err) {
          finish({ error: String(err) });
          return Response.error();
        }
      });
      port.postMessage({ path });
    }),
  );
});
self.addEventListener("fetch", (event) => {
  const handle = transfers.get(event.request.url);
  if (!handle) return;
  transfers.delete(event.request.url);
  event.respondWith(handle());
});
