const { chromium } = require("playwright-core"),
  fs = require("fs");
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const page = await browser.newPage({
      viewport: { width: 1300, height: 940 },
    });
    page.on("pageerror", (e) => console.error(e));
    page.on("console", (m) => {
      if (m.type() === "error") console.log(m.text().slice(0, 300));
    });
    await page.goto(process.argv[2]);
    const ready = () =>
      page.waitForFunction(
        () =>
          !document.querySelector("#compare").disabled &&
          /Pass|Reject/.test(document.querySelector("h2").innerText),
        null,
        { timeout: 40000 },
      );
    await ready();
    await page.click("#compare");
    await ready();
    console.log(await page.locator("#comparison").innerText());
    if ((await page.locator("#comparison strong").count()) !== 3)
      throw Error("comparison incomplete");
    await page.screenshot({ path: process.argv[3] + ".png", fullPage: true });
    const out = [];
    for (const cat of await page
      .locator("#category option")
      .evaluateAll((a) => a.map((s) => s.value))) {
      if (process.env.SHORT && cat !== "bottle") continue;
      const data = await page.evaluate(async (cat) => {
        const result = [];
        for (const mode of ["fp32", "int8"])
          for (const kind of ["patchcore", "student_teacher", "efficientad"]) {
            $("detector").value = kind;
            $("category").value = cat;
            $("mode").value = mode;
            await load();
            if ($("compare").disabled) throw Error($("truth").textContent);
            for (let i = 0; i < 12; i++) {
              const bad = await sample(i, token);
              const s = manifest[cat].samples[i];
              result.push({
                cat,
                kind,
                mode,
                path: "test/" + s.name + "/" + s.file,
                bad,
                score: +$("score").textContent,
                ms: +$("ms").dataset.time,
              });
            }
          }
        return result;
      }, cat);
      out.push(...data);
      console.log(cat, data.length);
      fs.writeFileSync(process.argv[3], JSON.stringify(out, null, 2) + "\n");
    }
    await page.setViewportSize({ width: 390, height: 850 });
    await page.selectOption("#detector", "fast");
    await ready();
    if (await page.evaluate(() => document.body.scrollWidth > innerWidth))
      throw Error("mobile overflow");
    await page.setInputFiles("#file", "docs/input.png");
    await page.waitForFunction(
      () => document.querySelector("#source").innerText === "LOCAL IMAGE",
    );
    await page.selectOption("#detector", "efficientad");
    await ready();
    if ((await page.locator("#source").innerText()) !== "LOCAL IMAGE")
      throw Error("image lost");
    await page.click("#compare");
    await ready();
    if ((await page.locator("#comparison strong").count()) !== 3)
      throw Error("uploaded image comparison");
    console.log("PASS");
  } finally {
    await browser.close();
  }
})();
