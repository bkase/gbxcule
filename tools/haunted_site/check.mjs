// Build the release and the page first. By default all checks run offline.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium, firefox, webkit } from "playwright";

const root = new URL("../../", import.meta.url);
const source = fileURLToPath(new URL("red.gb", root));
const output = fileURLToPath(new URL("target/haunted_neural_red.gb", root));
const live = process.argv[2] === "--production";
const site = live
  ? new URL("https://ghostcart.bkase.app/")
  : process.argv[2]
    ? pathToFileURL(process.argv[2])
    : new URL("target/haunted-site/index.html", root);
const engine = process.env.BROWSER || "chromium";
const browser = await { chromium, firefox, webkit }[engine].launch({
  executablePath: process.env.BROWSER_PATH,
});

try {
  const page = await browser.newPage({
    acceptDownloads: true,
    reducedMotion: "reduce",
    serviceWorkers: "block",
  });
  page.setDefaultTimeout(live ? 30000 : 10000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const allowed = live ? [site.href] : [];
  await page.route(/^https?:/, (route) => {
    const request = route.request();
    if (request.method() === "GET" && allowed.includes(request.url())) return route.continue();
    errors.push("Unexpected network request to " + new URL(request.url()).origin);
    return route.abort();
  });
  const response = await page.goto(site.href);
  if (live) {
    // Confirm the deployed document before giving the file picker a real ROM.
    const expected = await readFile(new URL("deploy/public/index.html", import.meta.url));
    assert(response?.ok() && (await response.body()).equals(expected), "Unexpected production HTML");
  }
  await page.evaluate(() => document.fonts.ready);
  const choose = page.locator("#choose");
  const download = page.locator("#download");
  const reset = page.locator("#reset");
  const picker = page.locator("#rom");

  for (const [width, height] of [
    [320, 568],
    [375, 667],
    [390, 844],
    [680, 900],
    [768, 1024],
    [1280, 720],
    [1440, 900],
  ]) {
    await page.setViewportSize({ width, height });
    const visible = await choose.evaluate(
      (element) =>
        document.documentElement.scrollWidth <= innerWidth &&
        element.getBoundingClientRect().bottom <= innerHeight &&
        element.scrollWidth <= element.clientWidth + 1,
    );
    assert(visible, "Check drop area and horizontal overflow at " + width + "x" + height);
  }

  // Neither input path needs the network, even when testing production.
  allowed.length = 0;

  async function expectError(message) {
    await page.getByRole("status").filter({ hasText: message }).waitFor();
    assert(!(await download.isVisible()));
    assert.equal(await download.getAttribute("href"), null);
  }
  async function checkDownload() {
    await download.waitFor();
    const done = page.waitForEvent("download");
    await download.click();
    const file = await done;
    assert.equal(file.suggestedFilename(), "haunted_neural_red.gb");
    const actual = await readFile(await file.path());
    assert(actual.equals(await readFile(output)), "Download differs from the native release");
    await file.delete();
    assert.equal(await page.locator("#stamp").textContent(), "ROM verified");
    await reset.click();
    assert.equal(await download.getAttribute("href"), null);
    assert.equal(await page.locator("#stamp").textContent(), "Awaiting ROM");
  }

  const badFile = { name: "red.gb", mimeType: "application/octet-stream", buffer: Buffer.alloc(1048576) };
  await picker.setInputFiles(badFile);
  await expectError("doesn't match");
  await picker.setInputFiles({ ...badFile, name: "red.zip", buffer: Buffer.alloc(24) });
  await expectError("Unzip");
  await picker.setInputFiles(output);
  await expectError("already patched");

  const chooserEvent = page.waitForEvent("filechooser");
  await choose.press("Enter");
  await (await chooserEvent).setFiles(source);
  await checkDownload();

  // Supply the local File through a separate input so the real drop listener runs.
  await page.evaluate(() => {
    const fixture = document.createElement("input");
    fixture.type = "file";
    fixture.id = "fixture";
    fixture.hidden = true;
    document.body.append(fixture);
  });
  await page.setInputFiles("#fixture", source);
  async function drop(count) {
    await choose.evaluate((button, count) => {
      const files = new DataTransfer();
      for (let n = 0; n < count; n++) files.items.add(document.querySelector("#fixture").files[0]);
      for (const type of ["dragenter", "dragover", "drop"]) {
        const event = new DragEvent(type, { dataTransfer: files, bubbles: true, cancelable: true });
        button.dispatchEvent(event);
        if (!event.defaultPrevented) throw Error("Unhandled " + type);
      }
    }, count);
  }
  await page.setViewportSize({ width: 375, height: 667 });
  await drop(2);
  await expectError("just one");
  await drop(1);
  await checkDownload();

  // Even with a valid base ROM, a damaged patch must never yield a download.
  await page.evaluate(() => {
    document.querySelector("#patch").textContent = "AAAA";
  });
  await drop(1);
  await expectError("couldn’t verify");

  // Test playback last. WebKit can keep buffering ranges after pause.
  const hasMovie = await page.locator(".watch").isVisible();
  if (live) assert(hasMovie, "The production build should offer the film");
  if (hasMovie) {
    if (live) allowed.push(new URL("film.mp4", site).href);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.locator(".watch").click();
    await page.evaluate(() => {
      document.querySelector("video").textTracks[0].mode = "showing";
    });
    await page.waitForFunction(() => {
      const video = document.querySelector("video");
      if (video.error) throw new Error(video.error.message || `Media error ${video.error.code}`);
      return (
        video.currentTime > 0 && Math.round(video.duration) === 120 && video.textTracks[0].cues?.length > 20
      );
    });
    await page.evaluate(() => {
      document.querySelector("video").currentTime = 105;
    });
    await page.waitForFunction(() => {
      const video = document.querySelector("video");
      if (video.error) throw new Error(video.error.message || `Media error ${video.error.code}`);
      return !video.seeking && video.readyState >= 2 && video.currentTime >= 105;
    });
    await page.keyboard.press("Escape");
    await page.waitForFunction(() => document.querySelector("video").paused);
  }
  assert.deepEqual(errors, []);
  console.log(engine, site.href, "passed");
} finally {
  await browser.close();
}
