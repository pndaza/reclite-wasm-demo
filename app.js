import { detInputSize, decodeDet, readingOrder, recWidth, ctcDecode, batchGroups, decodeBatch } from "./pipeline.js?v=18";

// Recognizer + charset come from Hugging Face (single source of truth;
// detector stays local). SW cache-first makes repeat visits offline —
// bump CACHE_VERSION in sw.js to pick up a new HF model.
const HF_BASE = "https://huggingface.co/pndaza/reclite-burmese-ocr/resolve/main";
const REC_MODEL_URL = `${HF_BASE}/model.onnx`;
const CHARSET_URL = `${HF_BASE}/charset.json`;

const $ = (id) => document.getElementById(id);
const status = (m) => { $("status").textContent = m; };

let detSession, recSession, chars, bitmap = null, recEP = "wasm", recBatches = 0, webgpuError = "";

// WASM EP; numThreads > 1 needs COOP/COEP headers (crossOriginIsolated),
// otherwise onnxruntime-web falls back to a single thread automatically.
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.wasm.simd = true;

async function createRecSession() {
  // WebGPU first (ort.all bundle); det stays WASM (already ~39 ms).
  if (navigator.gpu && ort.env.webgpu !== undefined) {
    try {
      const sess = await ort.InferenceSession.create(REC_MODEL_URL, {
        executionProviders: ["webgpu"], graphOptimizationLevel: "all",
      });
      recEP = "webgpu";
      return sess;
    } catch (e) {
      webgpuError = String(e && e.message || e).slice(0, 120);
      console.warn("WebGPU recognizer unavailable, using WASM:", e);
    }
  } else {
    webgpuError = !navigator.gpu ? "navigator.gpu missing" : "ort webgpu EP missing";
  }
  recEP = "wasm";
  return ort.InferenceSession.create(REC_MODEL_URL, {
    executionProviders: ["wasm"], graphOptimizationLevel: "all",
  });
}

async function loadModels() {
  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  // Sequential session creation: parallel create() races ort initWasm()
  // ("multiple calls to 'initWasm()' detected") and kills the WebGPU EP.
  status("Hugging Face ကနေ model download လုပ်နေပါသည်…");
  chars = await fetch(CHARSET_URL).then((r) => {
    if (!r.ok) throw new Error(`charset HTTP ${r.status}`);
    return r.json();
  }).then((j) => j.characters);
  detSession = await ort.InferenceSession.create("models/det.onnx", opts);
  recSession = await createRecSession();
  status(`အဆင်သင့် (rec: ${recEP}, threads: ${ort.env.wasm.numThreads})`);
  $("run").disabled = !bitmap;
}

function grayCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return [c, c.getContext("2d", { willReadFrequently: true })];
}

/** Detector: ink map (1 = ink) at long side 1024, white-padded to /32. */
async function detect(bmp) {
  const { scale, nw, nh, pw, ph } = detInputSize(bmp.width, bmp.height, 1024);
  const [, ctx] = grayCanvas(nw, nh);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, nw, nh);
  ctx.drawImage(bmp, 0, 0, nw, nh);
  const px = ctx.getImageData(0, 0, nw, nh).data;
  const input = new Float32Array(pw * ph); // 0 = white padding
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const i = (y * nw + x) * 4;
      const gray = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
      input[y * pw + x] = 1 - gray / 255;
    }
  }
  const t0 = performance.now();
  const out = await detSession.run({
    x: new ort.Tensor("float32", input, [1, 1, ph, pw]),
  });
  const ms = performance.now() - t0;
  const o = out[Object.keys(out)[0]];
  const [, , oh, ow] = o.dims;
  const boxes = readingOrder(decodeDet(o.data, oh, ow)).map((b) => ({
    x0: Math.max(0, b.x0 / scale), y0: Math.max(0, b.y0 / scale),
    x1: Math.min(bmp.width, b.x1 / scale), y1: Math.min(bmp.height, b.y1 / scale),
    score: b.score,
  })).filter((b) => b.x1 - b.x0 >= 4 && b.y1 - b.y0 >= 4);
  return { boxes, ms };
}

/** Crop pad 4px, resize H=48 exact width, 1ch gray [-1,1]. Returns {input,w}. */
function prepareCrop(bmp, box) {
  const pad = 4;
  const x0 = Math.max(0, Math.floor(box.x0) - pad);
  const y0 = Math.max(0, Math.floor(box.y0) - pad);
  const x1 = Math.min(bmp.width, Math.ceil(box.x1) + pad);
  const y1 = Math.min(bmp.height, Math.ceil(box.y1) + pad);
  const cw = x1 - x0, ch = y1 - y0;
  const w = recWidth(cw, ch);
  const [, ctx] = grayCanvas(w, 48);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, 48);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, x0, y0, cw, ch, 0, 0, w, 48);
  const px = ctx.getImageData(0, 0, w, 48).data;
  const input = new Float32Array(w * 48);
  for (let i = 0; i < w * 48; i++) {
    const gray = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2];
    input[i] = gray / 127.5 - 1;
  }
  return { input, w };
}

async function recognizeOne(crop) {
  const out = await recSession.run({
    x: new ort.Tensor("float32", crop.input, [1, 1, 48, crop.w]),
  });
  const o = out[Object.keys(out)[0]];
  return ctcDecode(o.data, o.dims[1], o.dims[2], chars, Math.ceil(crop.w / 4));
}

/**
 * Batched recognition: crops sorted/grouped by width (<=8/batch), right
 * padded with white (1.0) to bucket width, one run per batch, per-row
 * frame limit ceil(trueW/4). Original order preserved. WebGPU run failure
 * -> recreate WASM session and retry; batch failure -> single-line fallback.
 */
async function recognizeBatch(bmp, boxes) {
  const crops = boxes.map((b) => prepareCrop(bmp, b));
  const results = new Array(boxes.length);
  const groups = batchGroups(crops.map((c) => c.w), 8);
  recBatches = groups.length;
  for (let gi = 0; gi < groups.length; gi++) {
    const g = groups[gi];
    status(`ဖတ်နေပါသည်… batch ${gi + 1}/${groups.length}`);
    const B = g.idx.length, W = g.bucketW;
    const runBatch = async () => {
      const input = new Float32Array(B * 48 * W).fill(1.0); // white pad
      g.idx.forEach((ci, row) => {
        const c = crops[ci];
        for (let y = 0; y < 48; y++)
          input.set(c.input.subarray(y * c.w, (y + 1) * c.w), (row * 48 + y) * W);
      });
      const out = await recSession.run({
        x: new ort.Tensor("float32", input, [B, 1, 48, W]),
      });
      const o = out[Object.keys(out)[0]]; // [B, T, 182]
      return decodeBatch(o.data, B, o.dims[1], o.dims[2], chars,
        g.idx.map((ci) => crops[ci].w));
    };
    try {
      const rows = await runBatch();
      g.idx.forEach((ci, row) => { results[ci] = rows[row]; });
    } catch (e) {
      if (recEP === "webgpu") {
        // Session created but run failed: fall back to WASM and retry once.
        webgpuError = "run: " + String(e && e.message || e).slice(0, 120);
        console.warn("WebGPU run failed, using WASM:", e);
        recEP = "wasm";
        recSession = await ort.InferenceSession.create(REC_MODEL_URL, {
          executionProviders: ["wasm"], graphOptimizationLevel: "all",
        });
        try {
          const rows = await runBatch();
          g.idx.forEach((ci, row) => { results[ci] = rows[row]; });
          continue;
        } catch (e2) { /* single fallback below */ }
      }
      for (const ci of g.idx) results[ci] = await recognizeOne(crops[ci]);
    }
  }
  return results;
}

async function runOcr() {
  if (!bitmap || !detSession) return;
  $("run").disabled = true;
  status("စာကြောင်းခွဲနေပါသည်…");
  const t0 = performance.now();
  const { boxes, ms: detMs } = await detect(bitmap);
  const t1 = performance.now();
  const rec = await recognizeBatch(bitmap, boxes);
  const lines = boxes.map((box, i) => ({ box, ...rec[i] }));
  const recMs = performance.now() - t1;
  render(lines);
  $("timing").textContent =
    `det ${detMs.toFixed(0)} ms · rec ${recMs.toFixed(0)} ms (${boxes.length} lines, ${recBatches} batches, ${recEP}) · ` +
    `total ${(performance.now() - t0).toFixed(0)} ms`;
  status("");
  $("run").disabled = false;
  $("copy").disabled = lines.length === 0;
}

function render(lines) {
  const ov = $("overlay"), ol = $("lines");
  ov.innerHTML = ""; ol.innerHTML = "";
  const W = bitmap.width, H = bitmap.height;
  lines.forEach((ln, i) => {
    const d = document.createElement("div");
    d.className = "box";
    d.style.cssText = `left:${ln.box.x0 / W * 100}%;top:${ln.box.y0 / H * 100}%;` +
      `width:${(ln.box.x1 - ln.box.x0) / W * 100}%;height:${(ln.box.y1 - ln.box.y0) / H * 100}%`;
    d.innerHTML = `<i>${i + 1}</i>`;
    d.title = ln.text;
    const li = document.createElement("li");
    li.textContent = ln.text || "(ဗလာ)";
    const c = document.createElement("span");
    c.className = "conf";
    c.textContent = `${Math.round(ln.conf * 100)}%`;
    li.appendChild(c);
    const sel = () => {
      document.querySelectorAll(".sel").forEach((e) => e.classList.remove("sel"));
      d.classList.add("sel"); li.classList.add("sel");
    };
    d.onclick = sel; li.onclick = sel;
    ov.appendChild(d); ol.appendChild(li);
  });
  $("text").value = lines.map((l) => l.text).join("\n");
}

async function setImage(blob) {
  bitmap = await createImageBitmap(blob);
  $("img").src = URL.createObjectURL(blob);
  $("stage").style.aspectRatio = `${bitmap.width} / ${bitmap.height}`;
  $("stage").hidden = false;
  $("drop").querySelector("p").hidden = true;
  $("overlay").innerHTML = ""; $("lines").innerHTML = ""; $("text").value = "";
  $("timing").textContent = `${bitmap.width}×${bitmap.height}px`;
  $("run").disabled = !detSession;
  $("clear").disabled = false;
}

function clearAll() {
  bitmap = null;
  $("img").removeAttribute("src");
  $("stage").hidden = true;
  $("drop").querySelector("p").hidden = false;
  $("overlay").innerHTML = ""; $("lines").innerHTML = ""; $("text").value = "";
  $("timing").textContent = "";
  $("file").value = "";
  $("run").disabled = true; $("copy").disabled = true; $("clear").disabled = true;
  status(detSession ? "အဆင်သင့်" : "model တွေ load လုပ်နေပါသည်…");
}

$("file").onchange = (e) => e.target.files[0] && setImage(e.target.files[0]);
const loadSample = (name) => fetch(name).then((r) => r.blob()).then(setImage);
$("sample").onclick = () => loadSample("sample.png");
$("sample2").onclick = () => loadSample("sample2.png");
$("run").onclick = runOcr;
$("clear").onclick = clearAll;
const showTab = (which) => {
  $("tab-lines").classList.toggle("active", which === "lines");
  $("tab-text").classList.toggle("active", which === "text");
  $("lines").hidden = which !== "lines";
  $("text").hidden = which !== "text";
};
$("tab-lines").onclick = () => showTab("lines");
$("tab-text").onclick = () => showTab("text");
$("copy").onclick = () => navigator.clipboard.writeText($("text").value)
  .then(() => status("ကူးပြီးပါပြီ"));
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => {
  e.preventDefault(); drop.classList.remove("over");
  const f = e.dataTransfer.files[0];
  if (f) setImage(f);
};

loadModels().catch((e) => status("model load မရပါ (Hugging Face connection စစ်ပါ): " + e.message));

// PWA: cache models + app shell for offline use after the first visit.
if ("serviceWorker" in navigator &&
    (location.protocol === "https:" || location.hostname === "localhost")) {
  navigator.serviceWorker.register("sw.js")
    .then(async (reg) => {
      if (!bitmap) status("အဆင်သင့် · offline သုံးနိုင်ပါပြီ");
      // COOP/COEP headers injected by the SW only isolate the page on a
      // navigation the SW controls: reload once to gain multi-threading.
      if (!self.crossOriginIsolated && navigator.serviceWorker.controller &&
          !sessionStorage.getItem("coi-reloaded")) {
        sessionStorage.setItem("coi-reloaded", "1");
        location.reload();
      }
    })
    .catch(() => {});
}
