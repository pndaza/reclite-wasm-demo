// လိခိတ WASM Demo service worker.
// Bump CACHE_VERSION whenever models or app files change, otherwise
// returning visitors keep the old cached copy.
//
// Cross-origin isolation (coi-serviceworker pattern): GitHub Pages cannot
// send COOP/COEP headers, so we add them to responses here. That makes
// self.crossOriginIsolated true after one reload, which unlocks
// SharedArrayBuffer and therefore multi-threaded onnxruntime-web WASM.
// COEP credentialless (not require-corp) lets the jsdelivr CDN script/wasm
// load without CORP headers.
const CACHE_VERSION = "likhita-v15";

const PRECACHE = [
  "./",
  "index.html",
  "style.css?v=18",
  "app.js?v=18",
  "pipeline.js?v=18",
  "manifest.webmanifest",
  "icon-192.png",
  "icon-512.png",
  "sample.png",
  "sample2.png",
  "models/det.onnx",
];

// Recognizer + charset from Hugging Face. Precache best-effort (a HF
// outage must not fail SW install); runtime cache-first below also
// stores them on first real fetch. Bump CACHE_VERSION to pick up a
// new model pushed to HF main.
const HF_PRECACHE = [
  "https://huggingface.co/pndaza/reclite-burmese-ocr/resolve/main/model.onnx",
  "https://huggingface.co/pndaza/reclite-burmese-ocr/resolve/main/charset.json",
];

function withIsolationHeaders(res) {
  if (!res || res.type === "opaque" || res.status === 0) return res;
  const headers = new Headers(res.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "credentialless");
  headers.set("Cross-Origin-Resource-Policy", "cross-origin");
  return new Response(res.body, {
    status: res.status,
    statusText: res.statusText,
    headers,
  });
}

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(CACHE_VERSION)
      .then(async (c) => {
        await c.addAll(PRECACHE);
        // HF resolve redirects to a CDN; fetch CORS and put under the
        // resolve URL so app requests match. Failures are non-fatal.
        await Promise.allSettled(HF_PRECACHE.map(async (u) => {
          const res = await fetch(u, { mode: "cors" });
          if (res.ok) await c.put(u, res);
        }));
      })
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(
        keys.filter((k) => k !== CACHE_VERSION).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET") return;
  const sameOrigin = url.origin === self.location.origin;
  // onnxruntime-web CDN: ort.all.min.js plus the .wasm files it loads
  // dynamically at runtime — cache-first after the first online visit.
  const ortCdn = url.hostname === "cdn.jsdelivr.net" &&
    url.pathname.includes("onnxruntime-web");
  const hfModel = url.hostname === "huggingface.co" &&
    url.pathname.startsWith("/pndaza/reclite-burmese-ocr/resolve/");
  if (!sameOrigin && !ortCdn && !hfModel) return;

  e.respondWith(
    caches.match(e.request, { ignoreSearch: false }).then((hit) => {
      if (hit) return withIsolationHeaders(hit);
      return fetch(e.request).then((res) => {
        if (res.ok || res.type === "opaque") {
          const copy = res.clone();
          caches.open(CACHE_VERSION)
            .then((c) => c.put(e.request, copy))
            .catch(() => {}); // redirected/opaque put can fail; non-fatal
        }
        return withIsolationHeaders(res);
      }).catch(() => {
        // Offline navigation fallback to the cached app shell.
        if (e.request.mode === "navigate")
          return caches.match("index.html").then(withIsolationHeaders);
        throw new Error("offline and not cached: " + e.request.url);
      });
    })
  );
});
