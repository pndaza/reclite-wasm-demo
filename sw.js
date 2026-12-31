// လိခိတ WASM Demo service worker.
// Bump CACHE_VERSION whenever models or app files change, otherwise
// returning visitors keep the old cached copy.
const CACHE_VERSION = "likhita-v5";

const PRECACHE = [
  "./",
  "index.html",
  "style.css?v=8",
  "app.js?v=8",
  "pipeline.js?v=8",
  "manifest.webmanifest",
  "icon-192.png",
  "icon-512.png",
  "sample.png",
  "sample2.png",
  "models/det.onnx",
  "models/rec.onnx",
  "models/charset.json",
];

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(CACHE_VERSION)
      .then((c) => c.addAll(PRECACHE))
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
  // onnxruntime-web CDN: ort.min.js plus the .wasm files it loads
  // dynamically at runtime — cache-first after the first online visit.
  const ortCdn = url.hostname === "cdn.jsdelivr.net" &&
    url.pathname.includes("onnxruntime-web");
  if (!sameOrigin && !ortCdn) return;

  e.respondWith(
    caches.match(e.request, { ignoreSearch: false }).then((hit) => {
      if (hit) return hit;
      return fetch(e.request).then((res) => {
        if (res.ok || res.type === "opaque") {
          const copy = res.clone();
          caches.open(CACHE_VERSION).then((c) => c.put(e.request, copy));
        }
        return res;
      }).catch(() => {
        // Offline navigation fallback to the cached app shell.
        if (e.request.mode === "navigate") return caches.match("index.html");
        throw new Error("offline and not cached: " + e.request.url);
      });
    })
  );
});
