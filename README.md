# လိခိတ WASM Demo — Indra Tiny + RecLite

Browser ထဲမှာပဲ run တဲ့ Burmese OCR demo ပါ။ ပုံကို server ဆီ မပို့ပါ —
detection ရော recognition ရော onnxruntime-web (WASM) နဲ့ စက်ထဲမှာပဲ ဖတ်ပါတယ်။

- **Detector**: Indra Tiny (`models/det.onnx`, 112 KB, Apache-2.0) —
  ink map, long side 1024, core + top/bottom distance decode
- **Recognizer**: RecLite epoch 2 (8.4 MB, 2.16M params) — Hugging Face
  [pndaza/reclite-burmese-ocr](https://huggingface.co/pndaza/reclite-burmese-ocr)
  ကနေ `model.onnx` + `charset.json` download လုပ်ပါတယ်။ Detector ပဲ repo ထဲမှာ ရှိပါတယ် —
  1-channel, H=48, exact width, 182-class CTC greedy
- GT-10 (Python pipeline): CER 0.333%, line EMR 90.12%

## Run

```bash
cd reclite-wasm-demo
python3 -m http.server 8000
# browser မှာ http://localhost:8000 ဖွင့်ပါ
```

`file://` နဲ့ တိုက်ရိုက် ဖွင့်လို့ မရပါ (model fetch + module CORS ကြောင့်ပါ)။
onnxruntime-web ကို CDN (jsdelivr) က load လုပ်လို့ ပထမအကြိမ်မှာ internet လိုပါတယ်။

## PWA / Offline

Service worker (`sw.js`) က ပထမအကြိမ် online ဖွင့်ပြီးရင် model တွေ
(8.5 MB)၊ app file တွေ၊ sample ပုံတွေနဲ့ onnxruntime-web CDN file
(`ort.min.js` + `.wasm`) တွေကို Cache Storage မှာ သိမ်းထားပါတယ်။
နောက်အကြိမ်တွေမှာ download မလိုဘဲ **offline** အလုပ်လုပ်ပြီး
`manifest.webmanifest` ကြောင့် phone/desktop မှာ install လုပ်လို့လည်း ရပါတယ်။

Model (HF မှာ အသစ်တင်ရင် အပါအဝင်) သို့မဟုတ် app file ပြောင်းရင်
`sw.js` ထဲက `CACHE_VERSION` ကို တိုးပေးပါ — မတိုးရင် returning visitor တွေက
cache အဟောင်းပဲ ဆက်သုံးနေပါမယ်။

## Notes

- **Threads**: WASM multi-thread က COOP/COEP header
  (`Cross-Origin-Opener-Policy: same-origin`,
  `Cross-Origin-Embedder-Policy: require-corp`) ရှိမှ ရပါတယ်။
  `python3 -m http.server` မှာ မရှိလို့ single thread နဲ့ run ပါမယ် —
  header ထည့်ပေးတဲ့ server နဲ့ဆို အလိုအလျောက် 4 threads အထိ သုံးပါမယ်။
- ပထမ load မှာ model 8.5 MB download လုပ်ရပါမယ်။
- Single-column printed page အတွက်ပါ။ Curved/tight line တွေမှာ
  lovetech segmenter သုံးတဲ့ Likhita app က ပိုကောင်းပါတယ်။
- Line တွေကို တစ်ခုချင်း sequential ဖတ်ပါတယ် (batch မလုပ်ပါ —
  exact-width serving က accuracy အတွက် အရေးကြီးလို့ပါ)။

## Files

| | |
|---|---|
| `index.html` / `style.css` | UI (dark, Burmese labels) |
| `app.js` | model load, preprocess, OCR run, overlay render |
| `pipeline.js` | pure logic: det decode, reading order, CTC decode |
| `test_pipeline.mjs` | Node test (`node test_pipeline.mjs`) |
| `models/` | det.onnx ပဲ (recognizer + charset က Hugging Face က လာပါတယ်) |
| `sample.png` | နမူနာ ၁ — Pali page (`pali_myanmar_01`, GT-10) |
| `sample2.png` | နမူနာ ၂ — Myanmar page (`myanmar_02`, GT-10) |
| `sw.js` / `manifest.webmanifest` | PWA service worker + manifest (offline cache) |
| `icon-192.png` / `icon-512.png` | PWA icons |

နမူနာ button နှစ်ခုလုံးက ပုံကို load လုပ်ပြီး OCR အလိုအလျောက် run ပါတယ်။
JS det decode ကို Python `det_post.decode` နဲ့ sample page မှာ တိုက်စစ်ပြီးသားပါ —
box 28 ခု အတိအကျ တူပါတယ်။

## Live demo

**https://pndaza.github.io/reclite-wasm-demo/**

GitHub Pages (branch `main`, root) နဲ့ host ထားပါတယ်။ Path အားလုံး relative
ဖြစ်လို့ `/reclite-wasm-demo/` subpath အောက်မှာ အလုပ်လုပ်ပါတယ်။
GitHub Pages က COOP/COEP header မပေးလို့ WASM က **single thread** နဲ့
run ပါမယ်။

## Architecture

```
page image
  -> Indra Tiny detector (112 KB, ink map, long side 1024)
       core + top/bottom distance -> line boxes (reading order)
  -> crop each line (pad 4px, H=48, exact width, 1ch grayscale [-1,1])
  -> RecLite recognizer (2.16M params, 182-class CTC greedy)
  -> lines + transcript (overlay boxes, confidence, timings)
```

အရာအားလုံး browser ထဲ (onnxruntime-web WASM) မှာပဲ run ပြီး ပုံကို
server ဆီ မပို့ပါ။

## Results

GT-10 end-to-end (Python pipeline, matched-line): **CER 0.333%**,
**line EMR 90.12%** (252/253 body lines matched).
Browser canvas resize က Python PIL bicubic နဲ့ အတိအကျ မတူလို့
browser ရလာဒ် အနည်းငယ် ကွာနိုင်ပါတယ်။

## Licences

- Code (this repo): pn ၏ ကိုယ်ပိုင် code ပါ
- Indra Tiny detector: Apache-2.0
- RecLite recognizer: pn ၏ ကိုယ်ပိုင် model ပါ။ Training data ထဲမှာ
  burvision-burmese-ocr-lines-2m (**CC-BY-SA-4.0**, share-alike) ပါဝင်လို့
  model ကို ပြန်ဖြန့်ရင် အဲဒီ licence သတိထားပါ
- onnxruntime-web: MIT (CDN က load လုပ်ပါတယ်)
