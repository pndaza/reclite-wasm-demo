// Pure pipeline logic: Indra Tiny det decode + RecLite CTC decode.
// Ported from the Python e2e (det_post.decode / greedy_decode), no DOM here
// so it can be unit-tested in Node.

export const CORE_X_SHRINK = 0.15;
export const OUT_STRIDE = 2;
export const INPUT_MULTIPLE = 32;

/** Size of the detector input: long side -> longSide, padded to multiple of 32. */
export function detInputSize(w, h, longSide = 1024) {
  const scale = longSide / Math.max(w, h);
  const nw = Math.max(1, Math.round(w * scale));
  const nh = Math.max(1, Math.round(h * scale));
  const pw = Math.ceil(nw / INPUT_MULTIPLE) * INPUT_MULTIPLE;
  const ph = Math.ceil(nh / INPUT_MULTIPLE) * INPUT_MULTIPLE;
  return { scale, nw, nh, pw, ph };
}

/**
 * Decode detector output [3, h, w] (core logit, top dist, bottom dist),
 * flat Float32Array in CHW order. Returns boxes in detector-input pixels:
 * {x0, y0, x1, y1, score}. Mirrors det_post.decode (thresh 0.5, min_area 2,
 * 4-connectivity, mean top/bottom distance, x expand 0.15*lh capped 0.5*lh).
 */
export function decodeDet(out, h, w, thresh = 0.5, minArea = 2) {
  const hw = h * w;
  const prob = new Float32Array(hw);
  const mask = new Uint8Array(hw);
  for (let i = 0; i < hw; i++) {
    const p = 1 / (1 + Math.exp(-out[i]));
    prob[i] = p;
    mask[i] = p > thresh ? 1 : 0;
  }
  const lab = new Int32Array(hw);
  const boxes = [];
  const stack = [];
  for (let start = 0; start < hw; start++) {
    if (!mask[start] || lab[start]) continue;
    // flood fill one 4-connected component
    let area = 0, left = w, right = -1;
    let sumTop = 0, sumBot = 0, sumScore = 0;
    stack.length = 0;
    stack.push(start);
    lab[start] = 1;
    while (stack.length) {
      const i = stack.pop();
      const y = (i / w) | 0, x = i - y * w;
      area++;
      if (x < left) left = x;
      if (x > right) right = x;
      const cy = (y + 0.5) * OUT_STRIDE;
      sumTop += cy - out[hw + i];
      sumBot += cy + out[2 * hw + i];
      sumScore += prob[i];
      if (x > 0 && mask[i - 1] && !lab[i - 1]) { lab[i - 1] = 1; stack.push(i - 1); }
      if (x < w - 1 && mask[i + 1] && !lab[i + 1]) { lab[i + 1] = 1; stack.push(i + 1); }
      if (y > 0 && mask[i - w] && !lab[i - w]) { lab[i - w] = 1; stack.push(i - w); }
      if (y < h - 1 && mask[i + w] && !lab[i + w]) { lab[i + w] = 1; stack.push(i + w); }
    }
    if (area < minArea) continue;
    const y0 = sumTop / area, y1 = sumBot / area;
    const lh = Math.max(1, y1 - y0);
    const ex = Math.min(CORE_X_SHRINK * lh, 0.5 * lh);
    boxes.push({
      x0: left * OUT_STRIDE - ex,
      y0,
      x1: (right + 1) * OUT_STRIDE + ex,
      y1,
      score: sumScore / area,
    });
  }
  return boxes;
}

/** Single-column reading order: by centre-y, then x (as in the Python e2e). */
export function readingOrder(boxes) {
  return [...boxes].sort((a, b) => {
    const dy = (a.y0 + a.y1) / 2 - (b.y0 + b.y1) / 2;
    return Math.abs(dy) > 1e-6 ? dy : a.x0 - b.x0;
  });
}

/** Recognizer crop width for H=48 (resize_h48: clamp 16..1280, multiple of 4). */
export function recWidth(cropW, cropH) {
  let nw = Math.max(16, Math.min(1280, Math.round(cropW * 48 / Math.max(cropH, 1))));
  return Math.ceil(nw / 4) * 4;
}

/**
 * CTC greedy decode. logits: flat [T, C]; frameLimit caps T (true width/4).
 * Blank = 0. Returns {text, conf} where conf is the mean softmax prob of the
 * emitted (non-blank, non-repeat) tokens, 0 when nothing emitted.
 */
export function ctcDecode(logits, T, C, chars, frameLimit = T) {
  const t = Math.min(T, frameLimit);
  let text = "", prev = 0, confSum = 0, confN = 0;
  for (let i = 0; i < t; i++) {
    const off = i * C;
    let best = 0, bestV = logits[off];
    for (let c = 1; c < C; c++) {
      if (logits[off + c] > bestV) { bestV = logits[off + c]; best = c; }
    }
    if (best !== 0 && best !== prev) {
      text += chars[best];
      let denom = 0;
      for (let c = 0; c < C; c++) denom += Math.exp(logits[off + c] - bestV);
      confSum += 1 / denom;
      confN++;
    }
    prev = best;
  }
  return { text, conf: confN ? confSum / confN : 0 };
}

/**
 * Group line indices into recognition batches sorted by width. A batch
 * only holds lines whose widths are within MAX_WIDTH_RATIO of the
 * narrowest line in it: RecLite is NOT white-pad invariant, and padding
 * a short header (recW 220) to a body-line bucket (784) truncates its
 * final characters and drops confidence (measured 2026-12-31: exact
 * width conf 0.99-1.00, huge-pad batch 0.68-0.93, page numbers garbled).
 * Ratio 1.25 keeps batch output ~identical to single exact-width
 * (GT-10+samples: 2/334 lines differ vs 33/334 for fixed chunks of 8).
 * Returns [{idx:[original indices], bucketW}], bucket = max width /16.
 */
export const MAX_WIDTH_RATIO = 1.25;
export function batchGroups(widths, maxBatch = 8) {
  const order = widths.map((w, i) => [w, i]).sort((a, b) => a[0] - b[0]);
  const groups = [];
  let chunk = [];
  const flush = () => {
    if (!chunk.length) return;
    const maxW = chunk[chunk.length - 1][0];
    groups.push({
      idx: chunk.map(([, i]) => i),
      bucketW: Math.ceil(maxW / 16) * 16,
    });
    chunk = [];
  };
  for (const item of order) {
    if (chunk.length >= maxBatch ||
        (chunk.length && item[0] > chunk[0][0] * MAX_WIDTH_RATIO)) flush();
    chunk.push(item);
  }
  flush();
  return groups;
}

/**
 * Decode batched logits flat [B, T, C]; each row frame-limited to
 * ceil(trueW/4) so right-padding frames never emit. Returns [{text,conf}]
 * in batch row order.
 */
export function decodeBatch(logits, B, T, C, chars, trueWidths) {
  const out = [];
  for (let b = 0; b < B; b++) {
    const row = logits.subarray(b * T * C, (b + 1) * T * C);
    out.push(ctcDecode(row, T, C, chars, Math.ceil(trueWidths[b] / 4)));
  }
  return out;
}
