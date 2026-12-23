const { chromium } = require("playwright-core"),
  fs = require("fs"),
  assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: [
      "--use-fake-device-for-media-stream",
      "--use-fake-ui-for-media-stream",
      "--use-file-for-fake-video-capture=" + process.env.CAMERA,
    ],
  });
  try {
    const p = await browser.newPage();
    p.setDefaultTimeout(120000);
    p.on("pageerror", console.error);
    p.on("console", (m) => {
      if (m.type() === "error") console.log(m.text().slice(0, 250));
    });
    await p.goto(process.argv[2]);
    const ready = () =>
      p.waitForFunction(
        () =>
          !$("compare").disabled && /Pass|Reject/.test($("verdict").innerText),
      );
    await ready();
    await p.click("#precision");
    await ready();
    assert.equal(await p.locator("#comparison strong").count(), 2);
    const out = [];
    for (const cat of await p.evaluate(() => Object.keys(manifest))) {
      const rows = await p.evaluate(async (c) => {
        $("category").value = c;
        $("detector").value = "edge";
        $("mode").value = "int8";
        await load();
        if ($("compare").disabled) throw Error($("truth").innerText);
        let rows = [];
        for (let i = 0; i < 12; i++) {
          const bad = await sample(i, token),
            s = manifest[c].samples[i];
          rows.push([
            c,
            "test/" + s.name + "/" + s.file,
            +bad,
            $("score").innerText,
            $("family").textContent,
          ]);
        }
        return rows;
      }, cat);
      out.push(...rows);
      console.log(cat, rows.length);
      if (process.env.SHORT) break;
    }
    fs.writeFileSync(process.argv[3] + ".json", JSON.stringify(out));
    await p.setViewportSize({ width: 390, height: 844 });
    await p.screenshot({ path: process.argv[3] + ".png", fullPage: true });
    assert(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await p.setViewportSize({ width: 1280, height: 920 });
    for (const [kind, mode] of [
      ["fast", "int8"],
      ["edge", "int8"],
      ["native", "int8"],
      ["native", "fp32"],
    ]) {
      if (
        kind === "native" &&
        !(await p.evaluate(
          () => !!document.querySelector("option[value=native]"),
        ))
      )
        continue;
      if (
        kind === "native" &&
        mode === "fp32" &&
        !(await p.evaluate(() => cudaEnabled))
      )
        continue;
      await p.evaluate(
        async ([k, m]) => {
          $("category").value = "bottle";
          $("detector").value = k;
          $("mode").value = m;
          await load();
        },
        [kind, mode],
      );
      await ready();
      await p.click("#camera");
      await p.waitForFunction(() => $("fps").innerText !== "—");
      await p.click("#record");
      console.log(
        kind,
        mode,
        await p.evaluate(async () => {
          let n = 0;
          const observer = new MutationObserver(() => n++);
          observer.observe($("fps"), {
            childList: true,
            subtree: true,
            characterData: true,
          });
          let t = performance.now();
          await new Promise((r) => setTimeout(r, 3000));
          observer.disconnect();
          return [
            (n * 1000) / (performance.now() - t),
            $("kernel").textContent,
            $("feed").srcObject.getVideoTracks()[0].getSettings().frameRate,
          ];
        }),
      );
      const saved = p.waitForEvent("download");
      await p.click("#record");
      assert(fs.statSync(await (await saved).path()).size > 100);
      await p.click("#camera");
    }
  } finally {
    await browser.close();
  }
})();
