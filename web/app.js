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
const text = (key, value) => ($(key).textContent = value);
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
  previous = 0,
  current,
  results = [];
ort.env.wasm.numThreads = 1;
function stop() {
  token++;
  line = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $("feed").srcObject = null;
  previous = 0;
  text("fps", "—");
  text("camera", "Start camera");
  text("play", "▶ Start line");
}
function failure(e) {
  stop();
  text("status", "CHECK INPUT");
  text("verdict", "Unavailable");
  text("truth", e.message);
  console.error(e);
}
function draw() {
  if (!current) return;
  ctx.drawImage(current.picture, 0, 0, 480, 480);
  if (!$("overlay").checked || !current.bad) return;
  const { box } = current;
  ctx.lineWidth = 4;
  ctx.strokeStyle = "#ff5d21";
  ctx.fillStyle = "#ff5d2128";
  const rect = [
    box[0] * 5,
    box[1] * 5,
    (box[2] - box[0] + 1) * 5,
    (box[3] - box[1] + 1) * 5,
  ];
  ctx.fillRect(...rect);
  ctx.strokeRect(...rect);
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
  return { score, box, bad: score > threshold };
}
async function infer(picture, input, source, reference, id) {
  if (id !== token) return;
  tc.drawImage(input, 0, 0, 96, 96);
  const rgba = tc.getImageData(0, 0, 96, 96).data,
    vals = new Float32Array(27648);
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < 9216; i++)
      vals[c * 9216 + i] =
        (rgba[i * 4 + c] / 255 - [0.485, 0.456, 0.406][c]) /
        [0.229, 0.224, 0.225][c];
  const start = performance.now();
  const out = await session.run({
    image: new ort.Tensor("float32", vals, [1, 3, 96, 96]),
    bank,
    square,
  });
  const elapsed = performance.now() - start;
  if (id !== token) return;
  const { score, box, bad } = inspectMap(out.map.data);
  current = { picture, box, bad };
  draw();
  const color = bad ? "#b43519" : "#066d4d";
  text("verdict", bad ? "Reject" : "Pass");
  $("verdict").style.color = color;
  $("ms").dataset.time = elapsed;
  text("ms", elapsed.toFixed(1) + " ms");
  text("score", score.toFixed(4));
  text(
    "status",
    "●  " +
      cat.replace("_", " ").toUpperCase() +
      "  /  " +
      $("mode").value.toUpperCase(),
  );
  text("truth", reference);
  text("limit", "Limit " + threshold.toFixed(4));
  text("source", source);
  $("fill").style.width = Math.min(100, (50 * score) / threshold) + "%";
  $("fill").style.background = color;
  if (stream) {
    const now = performance.now();
    if (previous) text("fps", (1000 / (now - previous)).toFixed(1));
    previous = now;
  }
  return bad;
}
async function sample(n, id) {
  const row = manifest[cat].samples[n];
  const [view, im] = await Promise.all([
    image(cat + "/view" + n + ".png"),
    image(cat + "/" + n + ".png"),
  ]);
  if (id !== token) return;
  index = n;
  [...$("samples").children].forEach((el, i) =>
    el.setAttribute("aria-current", String(i === n)),
  );
  text("count", n + 1 + " / 12");
  return infer(
    view,
    im,
    "MVTec AD  /  " + row.file,
    "Label · " + row.name.replaceAll("_", " "),
    id,
  );
}
function updateLine() {
  const rejected = results.filter(Boolean).length;
  text("pass", "Pass · " + (results.length - rejected));
  text("reject", "Reject · " + rejected);
  $("history").replaceChildren(
    ...results.map((v) => {
      const mark = document.createElement("i");
      mark.style.background = v ? "#b43519" : "#066d4d";
      return mark;
    }),
  );
}
async function load() {
  stop();
  const id = token;
  cat = $("category").value;
  const mode = $("mode").value;
  results = [];
  updateLine();
  $("samples").replaceChildren();
  current = null;
  ctx.clearRect(0, 0, 480, 480);
  text("status", "LOADING MODEL");
  text("verdict", "Preparing…");
  const controls = ["camera", "upload", "play", "mode", "category", "save"];
  controls.forEach((k) => ($(k).disabled = true));
  try {
    if (session) await session.release();
    const path = mode === "int8" ? cat + "/int8.onnx" : "fp32.onnx";
    const [model, buf] = await Promise.all([
      ort.InferenceSession.create(path, { executionProviders: ["wasm"] }),
      fetch(cat + "/" + mode + ".bin").then((r) => r.arrayBuffer()),
    ]);
    session = model;
    const w = new Float32Array(buf),
      sq = new Float32Array(w.length);
    for (let i = 0; i < 384; i++)
      for (let j = 0; j < 256; j++) sq[j * 384 + i] = w[i * 256 + j] ** 2;
    bank = new ort.Tensor("float32", w, [384, 256]);
    square = new ort.Tensor("float32", sq, [256, 384]);
    threshold = manifest[cat][mode];
    manifest[cat].samples.forEach((s, i) => {
      const b = document.createElement("button"),
        img = new Image();
      img.src = cat + "/" + i + ".png";
      img.alt = s.name + " " + s.file;
      b.append(img);
      b.onclick = () => {
        stop();
        sample(i, token).catch(failure);
      };
      $("samples").append(b);
    });
    await sample(index, id);
    controls.forEach((k) => ($(k).disabled = false));
  } catch (e) {
    failure(e);
    $("category").disabled = $("mode").disabled = false;
  }
}
$("play").onclick = async () => {
  if (line) {
    stop();
    return;
  }
  stop();
  const id = token;
  line = true;
  results = [];
  updateLine();
  text("play", "Ⅱ Stop line");
  try {
    for (let n = 0; n < 12 && id === token; n++) {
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
    stop();
    return;
  }
  stop();
  const id = token;
  try {
    const video = $("feed");
    const media = await navigator.mediaDevices.getUserMedia({
      video: { frameRate: { ideal: 30 }, width: { ideal: 720 } },
      audio: false,
    });
    if (id !== token) {
      media.getTracks().forEach((t) => t.stop());
      return;
    }
    stream = media;
    video.srcObject = media;
    await video.play();
    text("camera", "Stop camera");
    text("count", "LIVE");
    const snap = document.createElement("canvas");
    snap.width = snap.height = 480;
    let busy = false;
    const loop = async () => {
      if (id !== token) return;
      if (video.requestVideoFrameCallback)
        video.requestVideoFrameCallback(loop);
      else requestAnimationFrame(loop);
      if (busy) return;
      busy = true;
      const w = video.videoWidth,
        h = video.videoHeight,
        l = Math.min(w, h);
      snap
        .getContext("2d")
        .drawImage(video, (w - l) / 2, (h - l) / 2, l, l, 0, 0, 480, 480);
      try {
        await infer(snap, snap, "CAMERA", "Unlabelled", id);
      } catch (e) {
        failure(e);
      } finally {
        busy = false;
      }
    };
    loop();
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
$("mode").onchange = load;
window.addEventListener("pagehide", stop);
fetch("manifest.json")
  .then((r) => r.json())
  .then((data) => {
    manifest = data;
    for (const key of Object.keys(data))
      $("category").add(new Option(key.replace("_", " "), key));
    return load();
  })
  .catch(failure);
