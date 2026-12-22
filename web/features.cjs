const ort = require("onnxruntime-web/wasm"),
  fs = require("fs");
ort.env.wasm.numThreads = 1;
(async () => {
  const root = process.argv[2];
  const model = await ort.InferenceSession.create(
    new Uint8Array(fs.readFileSync(root + "/encoder.onnx")),
    { executionProviders: ["wasm"] },
  );
  const data = fs.readFileSync(root + "/inputs.bin"),
    fd = fs.openSync(root + "/features.bin", "w");
  const times = [];
  for (let i = 0; i < data.length; i += 110592) {
    const x = new Float32Array(data.buffer, data.byteOffset + i, 27648);
    const t = performance.now();
    const pred = await model.run({
      image: new ort.Tensor("float32", x, [1, 3, 96, 96]),
    });
    times.push(performance.now() - t);
    fs.writeSync(fd, Object.values(pred)[0].data);
  }
  fs.closeSync(fd);
  fs.writeFileSync(root + "/times.json", JSON.stringify(times));
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
