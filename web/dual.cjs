const { chromium } = require("playwright-core"),
  fs = require("fs"),
  assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({
    executablePath: process.env.CHROME,
    args: [
      "--use-fake-device-for-media-stream",
      "--use-fake-ui-for-media-stream",
      "--use-file-for-fake-video-capture=" + process.env.CAMERA,
    ],
  });
  try {
    const p = await b.newPage({ viewport: { width: 1260, height: 860 } });
    p.setDefaultTimeout(90000);
    p.on("pageerror", (e) => console.error(e));
    p.on("console", (m) => {
      if (m.type() === "error") console.error(m.text().slice(0, 300));
    });
    await p.goto(process.argv[2]);
    const ready = async () => {
      await p.waitForFunction(
        () =>
          ["Pass", "Reject", "Unavailable"].includes(
            $("verdict").textContent,
          ) &&
          (!$("compare").disabled ||
            $("verdict").textContent === "Unavailable"),
      );
      if ((await p.locator("#verdict").innerText()) === "Unavailable")
        throw Error(await p.locator("#truth").innerText());
    };
    await ready();
    const modes = await p.evaluate(() =>
      Array.from($("detector").options, (o) => o.value).filter((k) =>
        k.startsWith("dual"),
      ),
    );
    console.log(modes);
    assert(modes.includes("dual"));
    for (const k of modes) {
      if (process.env.MODE && process.env.MODE !== k) continue;
      await p.evaluate(async (k) => {
        custom = null;
        $("detector").value = k;
        $("category").value = "bottle";
        $("mode").value = "int8";
        await load();
      }, k);
      await ready();
      console.log(
        k,
        await p.locator("#score").innerText(),
        await p.locator("#kernel").innerText(),
      );
      await p.click("#precision");
      await ready();
      assert.equal(await p.locator("#comparison strong").count(), 2);
      console.log(await p.locator("#comparison").innerText());
      await p.screenshot({
        path: process.argv[3] + k + ".png",
        fullPage: true,
      });
      await p.click("#camera");
      await p.waitForFunction(() => $("fps").innerText !== "—");
      const video = await p.evaluate(
        async (duration) => {
          const frames = [];
          const source = $("feed").srcObject.getVideoTracks()[0].getSettings();
          const start = performance.now();
          const obs = new MutationObserver(() =>
            frames.push({
              lowerBound: +$("score").dataset.lowerBound,
              frame: +$("fps").dataset.frame,
              time: +(performance.now() - start).toFixed(2),
              elapsed: +$("ms").textContent.split(" ")[0],
              model: parseFloat($("kernel").textContent.split("·")[1]),
              reject: $("verdict").textContent === "Reject",
            }),
          );
          obs.observe($("fps"), { childList: true });
          await new Promise((r) => setTimeout(r, duration));
          obs.disconnect();
          return {
            width: source.width,
            height: source.height,
            sourceFps: source.frameRate,
            duration: performance.now() - start,
            frames,
          };
        },
        Number(process.env.VIDEO_MS || 5000),
      );
      assert(video.frames.length > 0);
      if (process.env.MIN_FPS) {
        assert(video.sourceFps >= Number(process.env.MIN_FPS));
        assert(
          (video.frames.length * 1000) / video.duration >=
            Number(process.env.MIN_FPS),
        );
        assert(
          video.frames.every(
            (f, i, a) => f.frame > 0 && (!i || f.frame > a[i - 1].frame),
          ),
        );
      }
      fs.writeFileSync(
        process.argv[3] + k + "-video.json",
        JSON.stringify(video),
      );
      console.log(
        "camera",
        k,
        (video.frames.length * 1000) / video.duration,
        video.sourceFps,
      );
      await p.click("#camera");
      await p.setInputFiles("#file", "docs/input.png");
      await p.waitForFunction(() => $("source").textContent === "LOCAL IMAGE");
      await p.setViewportSize({ width: 390, height: 840 });
      assert(
        await p.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      await p.setViewportSize({ width: 1260, height: 860 });
      const out = [];
      for (const c of await p.evaluate(() => Object.keys(manifest))) {
        if (
          process.env.SHORT &&
          !["screw", "carpet", "bottle", "capsule"].includes(c)
        )
          continue;
        const results = await p.evaluate(
          async ({ k, c, num }) => {
            custom = null;
            $("detector").value = k;
            $("category").value = c;
            index = 0;
            await load();
            if ($("compare").disabled) throw Error($("truth").textContent);
            const rows = [];
            for (let i = 0; i < num; i++) {
              if (i) await sample(i, token);
              const s = manifest[c].samples[i];
              rows.push({
                product: c,
                path: "test/" + s.name + "/" + s.file,
                score: +$("score").textContent,
                reject: +current.bad,
                ms: +$("ms").dataset.time,
              });
            }
            return rows;
          },
          { k, c, num: process.env.SHORT ? 2 : 12 },
        );
        out.push(...results);
        fs.writeFileSync(process.argv[3] + k + ".json", JSON.stringify(out));
        console.log(c, results.length);
      }
    }
  } finally {
    await b.close();
  }
})();
