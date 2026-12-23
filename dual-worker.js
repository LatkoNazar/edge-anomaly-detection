// Keep the two-scale encoder and reference search off the UI thread.
importScripts("ort.wasm.min.js");
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL(".", self.location.href).href;
let kernel, encoder, product;
const loaded = {};
async function setup(cat, rows, fp32) {
  if (!kernel) {
    const { instance } = await WebAssembly.instantiate(
      await (await fetch("dual.wasm")).arrayBuffer(),
    );
    kernel = instance.exports;
  }
  const path = fp32 ? "dual/reference.onnx" : "dual/encoder.onnx";
  encoder = loaded[path] ??= await ort.InferenceSession.create(path, {
    executionProviders: ["wasm"],
  });
  if (product === cat) return;
  const res = await fetch("dual/" + cat + ".bin");
  if (!res.ok) throw Error("Cannot load dual reference bank");
  const raw = await res.arrayBuffer(),
    mem = kernel.memory.buffer;
  const count = 384 * (rows + 1024),
    links = 512 * Math.ceil(rows / 512) * 2;
  const offset = raw.byteLength - count - links;
  if (offset < 0 || rows > 28672) throw Error("Invalid reference bank");
  new Uint8Array(mem, kernel.bytes(), count).set(
    new Uint8Array(raw, offset, count),
  );
  new Uint8Array(mem, kernel.order(), links).set(
    new Uint8Array(raw, offset + count),
  );
  if (!kernel.init(rows)) throw Error("Invalid partition");
  product = cat;
  return raw.slice(0, offset);
}
let weights;
function refine(data, h, w) {
  const top = [];
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (!weights[i]) continue;
      let s = 0;
      for (let k = i - w; k <= i + w; k += w)
        s += data[k - 1] + data[k] + data[k + 1];
      s *= weights[i];
      if (top.length < 8 || s > top[7].s) {
        top.push({ i, s });
        top.sort((a, b) => b.s - a.s);
        top.length = Math.min(top.length, 8);
      }
    }
  const ids = new Set();
  for (const { i } of top)
    for (let j = i - w; j <= i + w; j += w)
      for (let k = -1; k <= 1; k++) ids.add(j + k);
  for (const i of ids) kernel.refine(i);
}
async function infer(rgb, h, w, detail) {
  const n = h * w,
    v = new Float32Array(n * 3);
  for (let c = 0; c < 3; c++) {
    const mean = Math.fround([0.485, 0.456, 0.406][c]),
      sd = Math.fround([0.229, 0.224, 0.225][c]);
    for (let i = 0; i < n; i++)
      v[c * n + i] = Math.fround(Math.fround(rgb[3 * i + c] / 255) - mean) / sd;
  }
  const { patches } = await encoder.run({
    image: new ort.Tensor("float32", v, [1, 3, h, w]),
  });
  const size = n / 64;
  if (patches.data.length !== size * 384 || size > 6400)
    throw Error("Unexpected descriptor shape");
  const mem = kernel.memory.buffer;
  new Float32Array(mem, kernel.input(), size * 384).set(patches.data);
  kernel.search(size, +detail);
  const distances = new Float32Array(mem, kernel.output(), size);
  if (detail) refine(distances, h / 8, w / 8);
  return distances.slice();
}
self.onmessage = async ({ data: { cat, rows, shape, x, y, fp32 } }) => {
  try {
    const blob = await setup(cat, rows, fp32);
    if (blob) weights = new Float32Array(blob);
    const start = performance.now();
    const a = await infer(x, shape[0] * 8, shape[1] * 8, true),
      b = await infer(y, 256, 256, false);
    postMessage({ a, b, ms: performance.now() - start, weights });
  } catch (e) {
    postMessage({ error: e.message || String(e) });
  }
};
