const { chromium } = require("playwright-core"),
  fs = require("fs");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: [
      "--use-fake-device-for-media-stream",
      "--use-fake-ui-for-media-stream",
      ...(process.env.CAMERA
        ? ["--use-file-for-fake-video-capture=" + process.env.CAMERA]
        : []),
    ],
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1240, height: 960 } });
    const errors = [];
    p.on("console", (m) => {
      if (m.type() === "error") console.log(m.text());
    });
    p.on("pageerror", (e) => console.log(e));
    p.on("pageerror", (e) => errors.push(String(e)));
    await p.goto(process.argv[2]);
    const ready = () =>
      p.waitForFunction(
        () =>
          !document.querySelector("#camera").disabled &&
          /Pass|Reject/.test(document.querySelector("h2").innerText),
        null,
        { timeout: 60000 },
      );
    await ready();
    await p.selectOption("#detector", "fast");
    await ready();
    await p.click("#camera");
    await p.waitForFunction(
      () => document.querySelector("#fps").innerText !== "—",
    );
    const live = await p.evaluate(async () => {
      const start = performance.now(),
        video = document.querySelector("#feed"),
        startFrames = video.getVideoPlaybackQuality().totalVideoFrames;
      let n = 0;
      const observer = new MutationObserver(() => n++);
      observer.observe(document.querySelector("#ms"), { childList: true });
      await new Promise((r) => setTimeout(r, 5000));
      observer.disconnect();
      const seconds = (performance.now() - start) / 1000;
      return {
        fps: n / seconds,
        videoFps:
          (video.getVideoPlaybackQuality().totalVideoFrames - startFrames) /
          seconds,
        sourceFps: video.srcObject.getVideoTracks()[0].getSettings().frameRate,
      };
    });
    console.log(live);
    await p.click("#camera");
    const results = [];
    for (const cat of await p
      .locator("#category option")
      .evaluateAll((nodes) => nodes.map((o) => o.value))) {
      if ((await p.inputValue("#category")) !== cat) {
        await p.selectOption("#category", cat);
        await ready();
      }
      for (const mode of ["int8", "fp32"]) {
        if ((await p.inputValue("#mode")) !== mode) {
          await p.selectOption("#mode", mode);
          await ready();
        }
        const rows = await p.evaluate(async () => {
          const rows = [];
          for (let n = 0; n < 12; n++) {
            const bad = await sample(n, token);
            const s = manifest[cat].samples[n];
            rows.push({
              cat,
              mode: $("mode").value,
              path: "test/" + s.name + "/" + s.file,
              bad,
              score: +$("score").textContent,
              ms: +$("ms").dataset.time,
            });
          }
          return rows;
        });
        results.push(...rows);
        console.log(cat, mode, rows.length);
      }
    }
    await p.setViewportSize({ width: 390, height: 850 });
    if (await p.evaluate(() => document.body.scrollWidth > innerWidth))
      errors.push("mobile overflow");
    await p.click("#play");
    await p.waitForFunction(
      () => document.querySelector("#history").childElementCount === 12,
    );
    if (errors.length || results.length !== 360)
      throw Error(JSON.stringify(errors) + " size " + results.length);
    fs.writeFileSync(
      process.argv[3],
      JSON.stringify({ live, results }, null, 2) + "\n",
    );
  } finally {
    await browser.close();
  }
})();
