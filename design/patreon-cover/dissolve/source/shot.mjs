// Rasterize the covers: node shot.mjs 1-suits 10-haze-middle
// Reads ../<name>.svg and writes ../<name>.png at 5000x1250, using the
// Playwright installed for app/web and the system Chrome.
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const { chromium } = createRequire(at("../../../../app/web/package.json"))(
  "playwright",
);
const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage({
  viewport: { width: 2500, height: 625 },
  deviceScaleFactor: 2,
});
for (const name of process.argv.slice(2)) {
  await page.goto(`file://${at(`../${name}.svg`)}`);
  await page.screenshot({ path: at(`../${name}.png`) });
}
await browser.close();
