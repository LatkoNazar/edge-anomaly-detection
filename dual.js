// The browser and loopback engines share framing, calibration and display.
const dual = (() => {
  let worker,
    queue = Promise.resolve(),
    models;
  async function init() {
    const r = await fetch("dual/models.json");
    if (!r.ok) throw Error("Dual models unavailable");
    models = await r.json();
    return models;
  }
  const canvas = document.createElement("canvas"),
    ctx = canvas.getContext("2d", { willReadFrequently: true });
  function pixels(im, w, h, geo) {
    canvas.width = w;
    canvas.height = h;
    ctx.imageSmoothingQuality = "high";
    if (geo) {
      const [cx, cy] = geo.center;
      ctx.fillStyle = "#d2d2d2";
      ctx.fillRect(0, 0, w, h);
      ctx.translate(w / 2, h / 2);
      ctx.scale(w, h / geo.fraction);
      ctx.rotate(-geo.angle);
      ctx.drawImage(im, -cx, -cy, 1, 1);
    } else ctx.drawImage(im, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data,
      rgb = new Uint8Array(w * h * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4) {
      rgb[j++] = rgba[i];
      rgb[j++] = rgba[i + 1];
      rgb[j++] = rgba[i + 2];
    }
    return rgb;
  }
  function geometry(im, cat) {
    const g = {
      center: [0.5, 0.5],
      angle: 0,
      fraction: cat === "capsule" ? 0.6 : 1,
    };
    if (cat !== "screw") return g;
    g.fraction = 1 / 3;
    const p = pixels(im, 160, 160),
      pts = [];
    let x = 0,
      y = 0;
    for (let k = 0; k < 160 * 160; k++) {
      if (
        0.299 * p[k * 3] + 0.587 * p[k * 3 + 1] + 0.114 * p[k * 3 + 2] <
        150
      ) {
        let a = k % 160,
          b = Math.floor(k / 160);
        pts.push([a, b]);
        x += a;
        y += b;
      }
    }
    if (pts.length <= 20) return g;
    x /= pts.length;
    y /= pts.length;
    let s = 0,
      t = 0;
    for (const [a, b] of pts) {
      s += (a - x) ** 2 - (b - y) ** 2;
      t += 2 * (a - x) * (b - y);
    }
    const angle = Math.atan2(t, s) / 2,
      c = Math.cos(angle),
      d = Math.sin(angle);
    const axis = pts
      .map(([a, b]) => [(a - x) * c + (b - y) * d, (b - y) * c - (a - x) * d])
      .sort((a, b) => a[0] - b[0]);
    const l = axis[Math.floor(axis.length * 0.01)][0],
      r = axis[Math.floor(axis.length * 0.99)][0];
    function variance(a) {
      let u = 0,
        v = 0;
      for (const [, b] of a) {
        u += b;
        v += b * b;
      }
      return v / a.length - (u / a.length) ** 2;
    }
    g.angle =
      angle +
      (variance(axis.filter((p) => p[0] < l + 24)) >
      variance(axis.filter((p) => p[0] > r - 24))
        ? Math.PI
        : 0);
    g.center = [(x + (c * (l + r)) / 2) / 160, (y + (d * (l + r)) / 2) / 160];
    return g;
  }
  function wasm(job) {
    const next = () =>
      new Promise((resolve, reject) => {
        if (!worker) worker = new Worker("dual-worker.js?v=1");
        worker.onmessage = ({ data }) =>
          data.error ? reject(Error(data.error)) : resolve(data);
        worker.onerror = (e) => {
          worker.terminate();
          worker = null;
          reject(Error(e.message || "Dual worker unavailable"));
        };
        worker.postMessage(job);
      });
    return (queue = queue.then(next, next));
  }
  async function native(cat, device, x, y, n) {
    const res = await fetch("/station/dual/" + cat + "/" + device, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: new Blob([x, y]),
    });
    if (!res.ok)
      throw Error("Local Dual inference failed. Try Dual · browser.");
    const map = new Float32Array(await res.arrayBuffer());
    if (map.length !== 2 * (n + 1024)) throw Error("Invalid map");
    return {
      ms: +res.headers.get("X-Inference-Ms"),
      lowerBound: res.headers.get("X-Score-Lower-Bound") === "1",
      a: map.subarray(0, n),
      b: map.subarray(n, n + 1024),
      weights: map.subarray(n + 1024),
    };
  }
  function measure(data, w, h, weights, base) {
    let factor = 1;
    if (base) {
      const v = data.slice().sort(),
        m = v.length / 2;
      factor = base / Math.max(1e-7, (v[m - 1] + v[m]) / 2);
    }
    const map = new Float32Array(w * h),
      top = [0, 0, 0, 0];
    for (let y = 1; y < h - 1; y++)
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        let total = 0;
        for (let k = i - w; k <= i + w; k += w)
          total += data[k - 1] + data[k] + data[k + 1];
        const value = (map[i] = (total / 9) * weights[i] * factor);
        if (value > top[0]) {
          top[0] = value;
          top.sort((a, b) => a - b);
        }
      }
    return { map, score: top.reduce((a, b) => a + b) / 4 };
  }
  function locate(a, b, w, h, geo, limit, score) {
    const map = new Float32Array(96 * 96),
      ca = Math.cos(geo.angle),
      sa = Math.sin(geo.angle);
    let peak = 0;
    for (let y = 0; y < 96; y++)
      for (let x = 0; x < 96; x++) {
        const dx = (x + 0.5) / 96 - geo.center[0],
          dy = (y + 0.5) / 96 - geo.center[1];
        const u = Math.floor((dx * ca + dy * sa + 0.5) * w),
          v = Math.floor(((dy * ca - dx * sa) / geo.fraction + 0.5) * h);
        const m = u >= 0 && u < w && v >= 0 && v < h ? a.map[v * w + u] : 0;
        const value = (map[y * 96 + x] = Math.hypot(
          m,
          b.map[Math.floor(y / 3) * 32 + Math.floor(x / 3)],
        ));
        peak = Math.max(peak, value);
      }
    const box = [95, 95, 0, 0],
      values = new Float32Array(1024);
    map.forEach((v, i) => {
      const x = i % 96,
        y = Math.floor(i / 96),
        j = Math.floor(x / 3) + 32 * Math.floor(y / 3);
      values[j] = Math.max(values[j], v);
      if (v >= peak * 0.92) {
        box[0] = Math.min(box[0], x);
        box[1] = Math.min(box[1], y);
        box[2] = Math.max(box[2], x);
        box[3] = Math.max(box[3], y);
      }
    });
    return { box, values, limit, score, bad: score > limit };
  }
  async function run(cat, input, device, sampleId) {
    const meta = models[cat],
      { rows, shape, base, limit, ranks } = meta,
      [h, w] = shape;
    const fixed = Number.isInteger(sampleId);
    const detail = fixed
      ? await image("dual/" + cat + "-" + sampleId + ".png")
      : input;
    const start = performance.now(),
      geo = fixed ? meta.geometry[sampleId] : geometry(input, cat);
    const x = pixels(detail, w * 8, h * 8, fixed ? null : geo),
      y = pixels(input, 256, 256);
    const r = device.startsWith("wasm")
      ? await wasm({ cat, rows, shape, x, y, fp32: device === "wasm32" })
      : await native(cat, device, x, y, h * w);
    const a = measure(r.a, w, h, r.weights, base[0]),
      b = measure(r.b, 32, 32, r.weights.subarray(w * h), base[1]);
    const score = Math.hypot(a.score, b.score);
    if (!Number.isFinite(score)) throw Error("Invalid Dual response");
    if (r.lowerBound && !(score > limit))
      throw Error("Invalid early rejection");
    const result = locate(a, b, w, h, geo, limit, score);
    return {
      ...result,
      calibration: ranks,
      kernel: r.ms,
      elapsed: performance.now() - start,
      lowerBound: r.lowerBound,
      device: device === "cpu_live" ? "CPU" : device.toUpperCase(),
    };
  }
  return { init, run };
})();
