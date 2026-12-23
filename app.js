"use strict";
const $ = (id) => document.getElementById(id),
  frame = $("frame"),
  ctx = frame.getContext("2d");
const tiny = document.createElement("canvas");
tiny.width = tiny.height = 96;
const tc = tiny.getContext("2d", { willReadFrequently: true });
const image = async (src) => {
  const im = new Image();
  im.src = src;
  await im.decode();
  return im;
};
const text = (key, value) =>
  (($(key).querySelector("span") || $(key)).textContent = value);
let chosen,
  encoder,
  scale,
  custom = null;
let manifest,
  session,
  bank,
  square,
  cat,
  threshold,
  index = 1,
  token = 0,
  stream,
  line = false,
  completed = [],
  current,
  results = [];
ort.env.wasm.numThreads = 1;
function stop() {
  token++;
  line = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $("feed").srcObject = null;
  completed.length = 0;
  text("fps", "—");
  text("camera", "Start camera");
  text("play", "Run line");
  $("liveRow").hidden = true;
}
function failure(e) {
  stop();
  resetResult();
  document.querySelector(".readout").dataset.state = "error";
  text("status", "CHECK INPUT");
  text("verdict", "Unavailable");
  text("truth", e.message);
  console.error(e);
}

const heat = document.createElement("canvas"),
  brush = heat.getContext("2d");
function draw() {
  if (!current) return;
  ctx.drawImage(current.picture, 0, 0, 480, 480);
  if (!$("overlay").checked) return;
  const values = current.values;
  const size = Math.sqrt(values.length);
  if (heat.width !== size) heat.width = heat.height = size;
  const pixels = brush.createImageData(size, size);
  const peak = Math.max(...values, current.limit, 1e-8);
  values.forEach((v, i) => {
    const t = Math.max(0, (v / peak - 0.48) / 0.52);
    pixels.data.set([255, 215 - 193 * t, 32, 215 * t], 4 * i);
  });
  brush.putImageData(pixels, 0, 0);
  ctx.drawImage(heat, 0, 0, 480, 480);
}
// Stack the rows in image order. Use the unthresholded map for the plot.
const plot = $("profile"),
  pen = plot.getContext("2d");
function drawProfile(values) {
  const n = Math.sqrt(values.length),
    peak = Math.max(1e-8, ...values);
  text("shape", n + " × " + n);
  pen.clearRect(0, 0, plot.width, plot.height);
  pen.lineWidth = 2.5;
  pen.strokeStyle = "#ffbd5d";
  pen.fillStyle = "#0d1117";
  for (let row = 0; row < n; row++) {
    const base = 82 + (142 * row) / (n - 1);
    const height = (col) => base - (77 * values[row * n + col]) / peak;
    const step = 708 / (n - 1);
    pen.beginPath();
    pen.moveTo(6, height(0));
    for (let col = 1; col < n - 1; col++) {
      pen.quadraticCurveTo(
        6 + col * step,
        height(col),
        6 + (col + 0.5) * step,
        (height(col) + height(col + 1)) / 2,
      );
    }
    pen.lineTo(714, height(n - 1));
    pen.stroke();
    pen.lineTo(714, 230);
    pen.lineTo(6, 230);
    pen.fill();
  }
}
const point = $("point");
const target = document.querySelector(".target");
target.onpointermove = (event) => {
  if (!current || event.pointerType === "touch") return;
  const rect = frame.getBoundingClientRect(),
    n = Math.sqrt(current.values.length);
  const x = Math.floor((n * (event.clientX - rect.left)) / rect.width);
  const y = Math.floor((n * (event.clientY - rect.top)) / rect.height);
  if (x < 0 || y < 0 || x >= n || y >= n) return;
  point.hidden = false;
  point.textContent =
    "[" + x + ", " + y + "]  " + current.values[y * n + x].toFixed(3);
};
target.onpointerleave = () => (point.hidden = true);
function resetResult() {
  point.hidden = true;
  pen.clearRect(0, 0, plot.width, plot.height);
  text("shape", "");
  delete document.querySelector(".readout").dataset.state;
  for (const key of ["ratio", "max", "limit", "kernel"]) text(key, "");
  for (const key of ["ms", "score", "rank"]) text(key, "—");
  $("fill").style.width = "0%";
  $("familyRow").hidden = true;
}
function inspectMap(data) {
  let score = -Infinity,
    box = [96, 96, 0, 0];
  const cutoff = Math.max(threshold, 0.9 * Math.max(...data));
  const get = (x, y) =>
    data[Math.min(11, Math.max(0, y)) * 12 + Math.min(11, Math.max(0, x))];
  for (let y = 0; y < 96; y++)
    for (let x = 0; x < 96; x++) {
      const u = (x + 0.5) / 8 - 0.5,
        v = (y + 0.5) / 8 - 0.5,
        i = Math.floor(u),
        j = Math.floor(v),
        a = u - i,
        b = v - j;
      const s =
        (get(i, j) * (1 - a) + get(i + 1, j) * a) * (1 - b) +
        (get(i, j + 1) * (1 - a) + get(i + 1, j + 1) * a) * b;
      score = Math.max(score, s);
      if (s > cutoff) {
        box = [
          Math.min(box[0], x),
          Math.min(box[1], y),
          Math.max(box[2], x),
          Math.max(box[3], y),
        ];
      }
    }
  if (!Number.isFinite(score)) throw Error("Invalid output");
  if (box[0] > box[2]) {
    const peak = data.indexOf(Math.max(...data));
    const x = (peak % 12) * 8,
      y = Math.floor(peak / 12) * 8;
    box = [x, y, x + 7, y + 7];
  }
  return { score, box, bad: score > threshold, values: data.slice() };
}
let familyNet,
  recorder,
  cudaEnabled = false;
function tagFor(kind, mode) {
  if (kind === "edge" || kind === "native")
    return mode === "int8" ? "edge" : "patchcore_fp32";
  return kind + "_" + mode;
}
async function classify(x, map) {
  const z = new Float32Array(4 * 128 * 128);
  const peak = Math.max(1e-7, ...map);
  for (let j = 0; j < 128; j++)
    for (let i = 0; i < 128; i++) {
      let at = j * 128 + i;
      for (let c = 0; c < 3; c++) {
        let k = c * 65536 + j * 512 + i * 2;
        z[c * 16384 + at] =
          (x.data[k] + x.data[k + 1] + x.data[k + 256] + x.data[k + 257]) / 4;
      }
      const u = (i + 0.5) / 4 - 0.5,
        v = (j + 0.5) / 4 - 0.5,
        a = Math.floor(u),
        b = Math.floor(v),
        du = u - a,
        dv = v - b;
      const get = (col, row) =>
        map[
          Math.min(31, Math.max(0, row)) * 32 + Math.min(31, Math.max(0, col))
        ];
      z[49152 + at] =
        ((1 - dv) * ((1 - du) * get(a, b) + du * get(a + 1, b)) +
          dv * ((1 - du) * get(a, b + 1) + du * get(a + 1, b + 1))) /
        peak;
    }
  const { prob } = await familyNet.run({
    image: new ort.Tensor("float32", z, [1, 4, 128, 128]),
  });
  const high = Math.max(...prob.data);
  return (
    ["Scratch / cut", "Spot / hole", "Surface change", "Shape / assembly"][
      prob.data.indexOf(high)
    ] +
    " · " +
    (100 * high).toFixed(0) +
    "%"
  );
}
const isDual = () => chosen?.startsWith("dual");
const dualDevice = (mode) =>
  ({ dual: "wasm", dual_cpu: "cpu", dual_gpu: "cuda" })[chosen] +
  (mode === "fp32" ? "32" : "");
const defaultHelp = $("help").textContent;
const labels = {
  dual: "Dual · WASM",
  dual_cpu: "Dual · CPU",
  dual_gpu: "Dual · GPU",
  edge: "PatchCore Edge",
  native: "Native",
  patchcore: "PatchCore",
  student_teacher: "Student–Teacher",
  efficientad: "EfficientAD",
  fast: "PatchCore · 96",
};
function qualityMap(data, weights, limit) {
  const values = Array.from(data, (v, i) => v * weights[i]);
  if (!values.every(Number.isFinite)) throw Error("Non-finite map");
  const top = [...values].sort((a, b) => b - a).slice(0, 4);
  const score = top.reduce((a, b) => a + b, 0) / 4,
    cut = Math.max(limit, top[3] * 0.92);
  const box = [96, 96, 0, 0];
  values.forEach((v, i) => {
    if (v >= cut) {
      const x = (i % 32) * 3,
        y = Math.floor(i / 32) * 3;
      box[0] = Math.min(box[0], x);
      box[1] = Math.min(box[1], y);
      box[2] = Math.max(box[2], x + 2);
      box[3] = Math.max(box[3], y + 2);
    }
  });
  return { score, bad: score > limit, box, values };
}
function tensor(input, n) {
  tiny.width = tiny.height = n;
  tc.imageSmoothingQuality = "high";
  tc.drawImage(input, 0, 0, n, n);
  const rgba = tc.getImageData(0, 0, n, n).data,
    vals = new Float32Array(n * n * 3);
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < n * n; i++)
      vals[c * n * n + i] =
        (Math.fround(rgba[i * 4 + c] / 255) -
          Math.fround([0.485, 0.456, 0.406][c])) /
        Math.fround([0.229, 0.224, 0.225][c]);
  return new ort.Tensor("float32", vals, [1, 3, n, n]);
}
const graph = (path) =>
  ort.InferenceSession.create(path, { executionProviders: ["wasm"] });
async function weights(tag) {
  const response = await fetch(cat + "/" + tag + ".bin");
  if (!response.ok) throw Error("Missing feature data");
  return new Float32Array(await response.arrayBuffer());
}
async function runQuality(model, kind, mode, input, w) {
  const start = performance.now();
  const x = tensor(input, 256);
  let feeds = { image: x };
  let map, kernel;
  if (kind === "native") {
    const device = mode === "int8" ? "cpu" : "cuda";
    const response = await fetch("/station/run/" + cat + "/" + device, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: x.data,
    });
    if (!response.ok) throw Error("Native inference unavailable");
    kernel = Number(response.headers.get("X-Inference-Ms"));
    map = new Float32Array(await response.arrayBuffer());
  } else {
    if (mode === "fp32") {
      const features = await encoder.run(feeds);
      feeds = ["patchcore", "edge"].includes(kind)
        ? features
        : { ...features, image: x };
    }
    const out = await model.run(feeds);
    map = out.map.data;
  }
  const tag = tagFor(kind, mode);
  const limit = manifest[cat][tag],
    result = qualityMap(map, w, limit);
  const family =
    familyNet && result.bad && ["patchcore", "edge", "native"].includes(kind)
      ? await classify(x, map)
      : null;
  return {
    ...result,
    kernel,
    family,
    tag,
    elapsed: performance.now() - start,
    limit,
  };
}
async function infer(
  picture,
  input,
  source,
  reference,
  id,
  accept = () => true,
) {
  if (id !== token) return;
  let prediction;
  if (isDual()) {
    prediction = await dual.run(
      cat,
      input,
      source === "CAMERA" && chosen === "dual_cpu" && $("mode").value === "int8"
        ? "cpu_live"
        : dualDevice($("mode").value),
      source.startsWith("MVTec") ? index : null,
    );
    if (id !== token || !accept()) return;
    threshold = prediction.limit;
  } else if (chosen === "fast") {
    const x = tensor(input, 96),
      start = performance.now();
    const out = await session.run({ image: x, bank, square });
    prediction = {
      ...inspectMap(out.map.data),
      elapsed: performance.now() - start,
    };
  } else
    prediction = await runQuality(
      session,
      chosen,
      $("mode").value,
      input,
      scale,
    );
  if (id !== token) return;
  if (source !== "CAMERA" || $("compare").disabled)
    $("compare").disabled = $("precision").disabled = false;
  const { score, box, bad, elapsed } = prediction;
  current = {
    picture,
    box,
    bad,
    input,
    source,
    reference,
    values: prediction.values,
    limit: threshold,
  };
  document.querySelector(".readout").dataset.state = bad ? "bad" : "good";
  text(
    "ratio",
    (prediction.lowerBound ? "≥ " : "") +
      (score / threshold).toFixed(2) +
      "× limit",
  );
  const ceiling = Math.max(2 * threshold, 1.12 * score);
  document
    .querySelector(".readout")
    .style.setProperty("--marker", (100 * threshold) / ceiling + "%");
  text("max", ceiling.toFixed(3));
  if (!source.startsWith("MVTec"))
    $("samples")
      .querySelector("[aria-current=true]")
      ?.removeAttribute("aria-current");
  draw();
  point.hidden = true;
  drawProfile(current.values);
  const calibration =
    prediction.calibration ?? manifest[cat].calibration?.[prediction.tag];
  text(
    "rank",
    calibration && !prediction.lowerBound
      ? (
          (100 * calibration.filter((v) => v <= score).length) /
          calibration.length
        ).toFixed(1) + "%"
      : "—",
  );
  $("familyRow").hidden = !prediction.family;
  text("family", prediction.family || "—");
  text(
    "kernel",
    prediction.kernel != null
      ? (prediction.device ?? ($("mode").value === "int8" ? "CPU" : "CUDA")) +
          " model · " +
          prediction.kernel.toFixed(2) +
          " ms"
      : "",
  );

  text("verdict", bad ? "Reject" : "Pass");

  $("ms").dataset.time = elapsed;
  text("ms", elapsed.toFixed(1) + " ms");
  text("score", (prediction.lowerBound ? "≥ " : "") + score.toFixed(4));
  $("score").dataset.lowerBound = prediction.lowerBound ? "1" : "0";
  text(
    "status",
    labels[chosen] +
      " / " +
      cat.replace("_", " ").toUpperCase() +
      "  /  " +
      $("mode").value.toUpperCase(),
  );
  text("truth", reference);
  text("limit", "Limit " + threshold.toFixed(4));
  text("source", source);
  $("fill").style.width = (100 * score) / ceiling + "%";

  if (stream) {
    const now = performance.now();
    completed.push(now);
    // Count completed decisions over a rolling second, keeping one prior
    // timestamp so slow browser backends still report a rate.
    while (completed.length > 2 && completed[1] <= now - 1000)
      completed.shift();
    if (completed.length > 1 && now > completed[0])
      text(
        "fps",
        ((1000 * (completed.length - 1)) / (now - completed[0])).toFixed(1),
      );
  }
  return bad;
}
async function sample(n, id) {
  const row = manifest[cat].samples[n];
  const [view, im] = await Promise.all([
    image(cat + "/view" + n + ".png"),
    image(cat + "/" + (chosen === "fast" ? "" : "input") + n + ".png"),
  ]);
  if (id !== token) return;
  index = n;
  custom = null;
  $("comparison").replaceChildren();
  [...$("samples").children].forEach((el, i) =>
    el.setAttribute("aria-current", String(i === n)),
  );
  text("count", n + 1 + " / 12");

  current = null;
  resetResult();
  ctx.drawImage(view, 0, 0, 480, 480);
  text("truth", row.name.replaceAll("_", " "));
  text("source", "MVTec AD  /  " + row.file);
  text("verdict", "Inspecting…");
  $("compare").disabled = $("precision").disabled = true;
  text("status", "Inspecting sample " + (n + 1) + "…");
  return infer(
    view,
    im,
    "MVTec AD  /  " + row.file,
    row.name.replaceAll("_", " "),
    id,
  );
}
function updateLine() {
  if (!results.length)
    for (const b of $("samples").children) delete b.dataset.result;
  const rejected = results.filter(Boolean).length;
  text("pass", "Pass · " + (results.length - rejected));
  text("reject", "Reject · " + rejected);
  $("history").replaceChildren(
    ...results.map((v, i) => {
      const mark = document.createElement("i");
      mark.style.background = v ? "var(--red)" : "var(--green)";
      const button = $("samples").children[i];
      button.dataset.result = v ? "reject" : "pass";
      button.style.setProperty("--result", mark.style.background);
      return mark;
    }),
  );
}
const lock = (busy) => {
  $("prev").disabled = $("next").disabled = busy;
  for (const k of [
    "camera",
    "upload",
    "play",
    "mode",
    "category",
    "detector",
    "save",
    "compare",
    "precision",
  ])
    $(k).disabled = busy;
  $("samples").inert = busy;
  if (!busy && chosen === "native" && !cudaEnabled) $("mode").disabled = true;
};
async function load() {
  stop();
  const id = token;
  cat = $("category").value;
  if ($("detector").value === "native" && !cudaEnabled)
    $("mode").value = "int8";
  const mode = $("mode").value;
  results = [];
  updateLine();
  $("samples").replaceChildren();
  current = null;
  resetResult();
  lock(true);
  ctx.clearRect(0, 0, 480, 480);
  text("status", "LOADING MODEL");

  text("truth", "Loading input…");

  text("verdict", "Preparing…");
  chosen = $("detector").value;
  text("precision", isDual() ? "Dual · FP32 vs INT8" : "256 px · FP32 vs INT8");
  text("compare", "Run all three");
  text(
    "help",
    !isDual()
      ? defaultHelp
      : {
          dual: "Two views · Browser CPU. INT8 weights expand to FP32. The FP32 control uses the original encoder with the same reference banks. Use 96 fast for higher live FPS.",
          dual_cpu:
            "Local CPU · INT8 storage, FP32 search. In camera mode ≥ marks a lower bound: the overview already exceeds the limit. Every pass requires both views.",
          dual_gpu:
            "Two views · Local GPU. INT8 weights expand to FP16. FP32 scans the full bank. Live FPS counts completed decisions. Frames stay on this machine.",
        }[chosen] +
          " Normal percentile ranks the score against calibration images.",
  );
  $("comparison").replaceChildren();
  try {
    if (session) {
      await session.release();
      session = null;
    }
    if (isDual()) {
      threshold = 0;
    } else if (chosen === "fast") {
      const path = mode === "int8" ? cat + "/int8.onnx" : "fp32.onnx";
      session = await graph(path);
      const w = await weights(mode),
        sq = new Float32Array(w.length);
      for (let i = 0; i < 384; i++)
        for (let j = 0; j < 256; j++) sq[j * 384 + i] = w[i * 256 + j] ** 2;
      bank = new ort.Tensor("float32", w, [384, 256]);
      square = new ort.Tensor("float32", sq, [256, 384]);
      threshold = manifest[cat][mode];
    } else {
      if (mode === "fp32" && !encoder) encoder = await graph("encoder.onnx");
      const tag = tagFor(chosen, mode);
      session =
        chosen === "native" ? null : await graph(cat + "/" + tag + ".onnx");
      scale = await weights(tag);
      threshold = manifest[cat][tag];
    }
    manifest[cat].samples.forEach((s, i) => {
      const b = document.createElement("button"),
        img = new Image();
      img.src = cat + "/" + i + ".png";
      img.alt = s.name + " " + s.file;
      b.title = i + 1 + " · " + s.name.replaceAll("_", " ");
      b.append(img);
      b.dataset.number = String(i + 1).padStart(2, "0");
      b.onclick = () => {
        stop();
        sample(i, token).catch(failure);
      };
      $("samples").append(b);
    });
    if (custom) await infer(custom, custom, "LOCAL IMAGE", "Unlabelled", id);
    else await sample(index, id);
    lock(false);
    $("mode").disabled = chosen === "native" && !cudaEnabled;
  } catch (e) {
    failure(e);
    $("detector").disabled =
      $("category").disabled =
      $("mode").disabled =
        false;
  }
}
$("play").onclick = async () => {
  if (line) {
    line = false;
    text("play", "Run line");
    return;
  }
  stop();
  const id = token;
  line = true;
  results = [];
  updateLine();
  text("play", "Stop line");
  try {
    for (let n = 0; n < 12 && line && id === token; n++) {
      const bad = await sample(n, id);
      if (id !== token) return;
      results.push(bad);
      updateLine();
      await new Promise((r) => setTimeout(r, 800));
    }
    if (id === token) stop();
  } catch (e) {
    failure(e);
  }
};
$("camera").onclick = async () => {
  if (stream) {
    custom = current?.picture;
    stop();
    return;
  }
  stop();
  const id = token;
  try {
    const video = $("feed");
    const highRate = chosen === "dual_gpu" && $("mode").value === "int8";
    const media = await navigator.mediaDevices.getUserMedia({
      video: {
        frameRate: { ideal: highRate ? 60 : 30 },
        width: { ideal: 720 },
      },
      audio: false,
    });
    if (id !== token) {
      media.getTracks().forEach((t) => t.stop());
      return;
    }
    custom = null;
    $("comparison").replaceChildren();
    stream = media;
    video.srcObject = media;
    await video.play();
    text("camera", "Stop camera");
    text("count", "LIVE");
    $("liveRow").hidden = false;
    // Bound the camera queue and discard stale replies.
    $("fps").title =
      "Camera input: " +
      (media.getVideoTracks()[0].getSettings().frameRate ?? "unknown") +
      " FPS. Counter shows completed decisions/s.";
    const slots = Array.from(
      {
        length: highRate
          ? 3
          : chosen === "dual_cpu" && $("mode").value === "int8"
            ? 2
            : 1,
      },
      () => {
        const snap = document.createElement("canvas");
        snap.width = snap.height = isDual()
          ? Math.min(1024, video.videoHeight, video.videoWidth)
          : 480;
        return snap;
      },
    );
    let submitted = 0,
      displayed = 0;
    let lastTime = -1;
    const loop = async (_now, metadata) => {
      if (id !== token) return;
      if (video.requestVideoFrameCallback)
        video.requestVideoFrameCallback(loop);
      else requestAnimationFrame(loop);
      const sourceTime = metadata?.mediaTime ?? video.currentTime;
      if (sourceTime === lastTime) return;
      lastTime = sourceTime;
      const snap = slots.pop();
      if (!snap) return;
      const seq = ++submitted;
      const w = video.videoWidth,
        h = video.videoHeight,
        l = Math.min(w, h);
      snap
        .getContext("2d")
        .drawImage(
          video,
          (w - l) / 2,
          (h - l) / 2,
          l,
          l,
          0,
          0,
          snap.width,
          snap.height,
        );
      try {
        await infer(snap, snap, "CAMERA", "Unlabelled", id, () => {
          if (seq <= displayed) return false;
          displayed = seq;
          $("fps").dataset.frame = seq;
          return true;
        });
      } catch (e) {
        if (id === token) failure(e);
      } finally {
        slots.push(snap);
      }
    };
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(loop);
    else requestAnimationFrame(loop);
  } catch (e) {
    failure(e);
  }
};
$("upload").onclick = () => $("file").click();
$("file").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  stop();
  const id = token;
  const url = URL.createObjectURL(file);
  try {
    const im = await image(url);
    if (id !== token) return;
    custom = im;
    $("comparison").replaceChildren();
    text("count", "LOCAL");
    await infer(im, im, "LOCAL IMAGE", "Unlabelled", id);
  } catch (e) {
    failure(e);
  } finally {
    URL.revokeObjectURL(url);
    e.target.value = "";
  }
};
$("save").onclick = () => {
  const link = document.createElement("a");
  link.download = cat + "-inspection.png";
  link.href = frame.toDataURL();
  link.click();
};
$("overlay").onchange = draw;
$("category").onchange = () => {
  index = 1;
  load();
};
$("mode").onchange = async () => {
  const running = !!stream;
  await load();
  if (running && !$("camera").disabled) $("camera").click();
};
$("detector").onchange = load;
$("compare").onclick = () => compare(false);
$("precision").onclick = () => compare(true);
async function compare(pair) {
  if (!current) return;
  const camera = !!stream;
  if (camera) {
    const frozen = document.createElement("canvas");
    frozen.width = frozen.height = current.picture.width;
    frozen.getContext("2d").drawImage(current.picture, 0, 0);
    current.picture = frozen;
  }
  stop();
  lock(true);
  const panel = $("comparison");
  panel.replaceChildren();
  try {
    const mode = $("mode").value;
    let input = current.input;
    if (camera) {
      custom = current.picture;
      input = custom;
    }
    if (!custom) input = await image(cat + "/input" + index + ".png");
    const dualPair = pair && isDual();
    if (!dualPair && mode === "fp32" && !encoder)
      encoder = await graph("encoder.onnx");
    const selected =
      chosen === "fast" ? "patchcore" : chosen === "native" ? "edge" : chosen;
    const jobs = pair
      ? ["fp32", "int8"].map((m) => [selected, m])
      : ["patchcore", "student_teacher", "efficientad"].map((k) => [k, mode]);
    if (pair && !dualPair && !encoder) encoder = await graph("encoder.onnx");
    for (const [kind, mode] of jobs) {
      const tag = tagFor(kind, mode),
        card = document.createElement("div");
      panel.append(card);
      card.textContent = labels[kind] + " · Loading…";
      const m = dualPair
        ? null
        : kind === chosen && mode === $("mode").value
          ? session
          : await graph(cat + "/" + tag + ".onnx");
      try {
        const r = dualPair
          ? await dual.run(cat, input, dualDevice(mode), custom ? null : index)
          : await runQuality(m, kind, mode, input, await weights(tag));
        const title = document.createElement("b"),
          score = document.createElement("strong"),
          timing = document.createElement("small");
        title.textContent = labels[kind];
        score.textContent =
          (r.bad ? "Reject" : "Pass") +
          " · " +
          (r.score / r.limit).toFixed(2) +
          "× limit";
        score.style.color = r.bad ? "var(--red)" : "var(--green)";
        timing.textContent =
          mode.toUpperCase() + " / " + r.elapsed.toFixed(1) + " ms";
        const view = document.createElement("canvas");
        view.width = view.height = 320;
        view.setAttribute("aria-label", labels[kind] + " anomaly map");
        const v = view.getContext("2d");
        v.drawImage(current.picture, 0, 0, 320, 320);
        const heat = document.createElement("canvas");
        heat.width = heat.height = 32;
        const h = heat.getContext("2d");
        r.values.forEach((val, i) => {
          const a = Math.max(0, Math.min(0.8, (val / r.limit - 0.4) * 1.1));
          h.fillStyle = "rgba(255,72,0," + a + ")";
          h.fillRect(i % 32, Math.floor(i / 32), 1, 1);
        });
        v.drawImage(heat, 0, 0, 320, 320);
        card.replaceChildren(title, view, score, timing);
      } finally {
        if (m && m !== session) await m.release();
      }
    }
  } catch (e) {
    panel.textContent = e.message;
  } finally {
    lock(false);
  }
}
$("record").hidden = !window.MediaRecorder || !frame.captureStream;
$("record").onclick = () => {
  if (recorder?.state === "recording") {
    recorder.stop();
    return;
  }
  const media = frame.captureStream(30),
    parts = [];
  recorder = new MediaRecorder(media);
  recorder.ondataavailable = (e) => parts.push(e.data);
  recorder.onstop = () => {
    media.getTracks().forEach((t) => t.stop());
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(parts, { type: recorder.mimeType }));
    a.download =
      "inspection." + (recorder.mimeType.includes("mp4") ? "mp4" : "webm");
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    text("record", "Record");
    $("record").classList.remove("active");
  };
  recorder.start();
  text("record", "Stop recording");
  $("record").classList.add("active");
};

$("watch").onclick = () => {
  if (stream) $("camera").click();
  if (line) $("play").click();
  $("movie").showModal();
  $("movie")
    .querySelector("video")
    .play()
    .catch(() => {});
};
$("close").onclick = () => $("movie").close();
$("movie").onclose = () => $("movie").querySelector("video").pause();
function expand() {
  const on = $("viewer").classList.toggle("zoom");
  $("expand").title = on ? "Exit enlarged view" : "Expand image";
  $("expand").setAttribute("aria-label", $("expand").title);
  for (const node of document.querySelectorAll(
    "header,.heading,.settings,.readout,.samples,.comparison,details,footer",
  ))
    node.inert = on;
}
$("expand").onclick = expand;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("viewer").classList.contains("zoom")) expand();
});
for (const [key, step] of [
  ["prev", -1],
  ["next", 1],
]) {
  $(key).onclick = () => {
    const buttons = $("samples").children;
    if (buttons.length)
      buttons[(index + step + buttons.length) % buttons.length].click();
  };
}
lock(true);
window.addEventListener("pagehide", stop);
fetch("manifest.json?v=5")
  .then((r) => r.json())
  .then(async (data) => {
    manifest = data;
    if (!Object.values(data)[0]?.edge && $("detector").value === "edge")
      $("detector").value = "patchcore";
    if (Object.values(data)[0]?.edge) {
      $("detector").querySelector('[value="edge"]').hidden = false;
      familyNet = await graph("family.onnx");
      let dualReady = false;
      try {
        await dual.init();
        dualReady = true;
        $("detector").add(new Option("PatchCore Dual · Browser", "dual"), 0);
        $("detector").value = "dual";
      } catch {
        /* A legacy site can still serve its smaller graphs. */
      }
      if (["127.0.0.1", "localhost", "[::1]"].includes(location.hostname)) {
        async function usage() {
          try {
            let r = await fetch("/station/usage");
            if (!r.ok) return;
            let u = await r.json();
            cudaEnabled = u.cuda;
            if (
              dualReady &&
              u.dual &&
              !$("detector").querySelector('[value="dual_cpu"]')
            ) {
              $("detector").add(
                new Option("PatchCore Dual · CPU", "dual_cpu"),
                0,
              );
              if (u.cuda)
                $("detector").add(
                  new Option("PatchCore Dual · GPU", "dual_gpu"),
                  0,
                );
              if (!chosen)
                $("detector").value = u.cuda ? "dual_gpu" : "dual_cpu";
            }
            if (!$("detector").querySelector('[value="native"]'))
              $("detector").add(
                new Option(
                  u.cuda ? "Local · CPU INT8 / CUDA FP32" : "Local · CPU INT8",
                  "native",
                ),
              );
            text(
              "usage",
              "Host CPU " +
                (u.cpu == null ? "n/a" : u.cpu + "%") +
                " · NVIDIA GPU " +
                (u.gpu == null ? "n/a" : u.gpu + "%"),
            );
            setTimeout(usage, 2500);
          } catch {
            text("usage", "Monitor disconnected");
          }
        }
        await usage();
      }
    }
    for (const key of Object.keys(data))
      $("category").add(new Option(key.replace("_", " "), key));
    return load();
  })
  .catch(failure);
