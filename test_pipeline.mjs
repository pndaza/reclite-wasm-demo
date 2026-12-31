// Node tests for pipeline.js (no browser / no onnxruntime needed).
// Run: node test_pipeline.mjs [det_out.bin h w]  — optional comparison
// against a raw detector output dumped by Python.
import { readFileSync } from "node:fs";
import { detInputSize, decodeDet, readingOrder, recWidth, ctcDecode, batchGroups, decodeBatch } from "./pipeline.js";

let fail = 0;
const eq = (name, got, want) => {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  console.log(`${ok ? "ok" : "FAIL"} ${name}: ${JSON.stringify(got)}`);
  if (!ok) { console.log(`  want ${JSON.stringify(want)}`); fail++; }
};

// detInputSize: long side 1024, pad /32
eq("size 1200x1800", detInputSize(1200, 1800),
   { scale: 1024 / 1800, nw: 683, nh: 1024, pw: 704, ph: 1024 });

// synthetic det output: one core band rows 10..14, cols 20..99,
// top dist = cy-16, bottom dist = 44-cy  -> box y 16..44, lh 28,
// x expand min(0.15*28, 14)=4.2 -> x 40-4.2 .. 200+4.2
{
  const h = 64, w = 128, out = new Float32Array(3 * h * w).fill(-10);
  for (let y = 10; y <= 14; y++) for (let x = 20; x <= 99; x++) {
    const i = y * w + x, cy = (y + 0.5) * 2;
    out[i] = 10; out[h * w + i] = cy - 16; out[2 * h * w + i] = 44 - cy;
  }
  const [b] = decodeDet(out, h, w);
  eq("det box", [b.x0, b.y0, b.x1, b.y1].map((v) => Math.round(v * 10) / 10),
     [35.8, 16, 204.2, 44]);
  eq("det score~1", b.score > 0.999, true);
  eq("det empty", decodeDet(new Float32Array(3 * 8 * 8).fill(-10), 8, 8), []);
}

// reading order: centre-y then x
eq("order", readingOrder([
  { x0: 0, y0: 50, x1: 9, y1: 60 }, { x0: 5, y0: 10, x1: 9, y1: 20 },
  { x0: 0, y0: 10, x1: 4, y1: 20 },
]).map((b) => [b.x0, b.y0]), [[0, 10], [5, 10], [0, 50]]);

// recWidth
eq("recWidth 800x40", recWidth(800, 40), 960);
eq("recWidth tiny", recWidth(10, 40), 16);
eq("recWidth cap", recWidth(4000, 40), 1280);

// CTC: tokens a a blank a b b -> "aab"; frameLimit truncates
{
  const chars = ["<blank>", "a", "b"];
  const seq = [1, 1, 0, 1, 2, 2];
  const logits = new Float32Array(seq.length * 3).fill(-5);
  seq.forEach((t, i) => { logits[i * 3 + t] = 5; });
  eq("ctc", ctcDecode(logits, 6, 3, chars).text, "aab");
  eq("ctc conf~1", ctcDecode(logits, 6, 3, chars).conf > 0.99, true);
  eq("ctc limit", ctcDecode(logits, 6, 3, chars, 3).text, "a");
}

// batchGroups: sorted by width, bucket /16, original indices preserved;
// widths within ratio 1.25 of the narrowest line only (huge white pad
// truncates short headers), so 500 and 900 must not share a batch.
eq("batchGroups", batchGroups([900, 100, 500, 120], 2),
   [{ idx: [1, 3], bucketW: 128 }, { idx: [2], bucketW: 512 },
    { idx: [0], bucketW: 912 }]);
eq("batchGroups header+body", batchGroups([220, 44, 760, 776, 788]),
   [{ idx: [1], bucketW: 48 }, { idx: [0], bucketW: 224 },
    { idx: [2, 3, 4], bucketW: 800 }]);
eq("batchGroups empty", batchGroups([]), []);

// decodeBatch: row slicing + per-row frame limit (pad frames ignored)
{
  const chars = ["<blank>", "a", "b"];
  const B = 2, T = 4, C = 3;
  const logits = new Float32Array(B * T * C).fill(-5);
  const set = (b, t, tok) => { logits[(b * T + t) * C + tok] = 5; };
  // row0 trueW=8 -> limit 2 frames: a b | a a (pad, ignored)
  set(0, 0, 1); set(0, 1, 2); set(0, 2, 1); set(0, 3, 1);
  // row1 trueW=16 -> limit 4: b b blank a
  set(1, 0, 2); set(1, 1, 2); set(1, 2, 0); set(1, 3, 1);
  eq("decodeBatch", decodeBatch(logits, B, T, C, chars, [8, 16]).map((r) => r.text),
     ["ab", "ba"]);
}

// optional: compare against Python-dumped detector output
if (process.argv[2]) {
  const buf = readFileSync(process.argv[2]);
  const out = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
  const h = +process.argv[3], w = +process.argv[4];
  const boxes = readingOrder(decodeDet(out, h, w));
  console.log(`det boxes from python dump: ${boxes.length}`);
  for (const b of boxes)
    console.log([b.x0, b.y0, b.x1, b.y1, b.score].map((v) => v.toFixed(2)).join(" "));
}
process.exit(fail ? 1 : 0);
