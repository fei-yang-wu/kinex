// Screenshot every HUD frame with headless Chrome over the raw DevTools protocol.
// SIMULATION-ONLY OFFLINE RENDERING. Node >= 22 (built-in WebSocket), no packages.
//
//   node hud_render.mjs --page hud.html --data hud_data.json.js --film <main png dir> \
//        --macro <macro png dir> --occ <occluder dir> --pip <pip dir> --out <frames dir> [--frames 0,10,20]
//
// Each frame: setFrame(i) (awaits every image and the WebGL draw), then
// Page.captureScreenshot at 1920x1080, device scale 1. Existing PNGs are skipped.
import { spawn } from "node:child_process";
import { mkdtempSync, mkdirSync, existsSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1]]] : acc), []));
const profile = mkdtempSync(join(tmpdir(), "hud-chrome-"));
const chrome = spawn("/usr/bin/google-chrome", [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check",
  "--allow-file-access-from-files", "--hide-scrollbars", "--force-color-profile=srgb", "--window-size=1920,1080",
  "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu-vsync", "--font-render-hinting=none", "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise((ok, bad) => {
  let buf = "";
  chrome.stderr.on("data", (d) => { buf += d; const m = buf.match(/DevTools listening on (ws:\/\/\S+)/); if (m) ok(m[1]); });
  chrome.on("exit", (c) => bad(new Error("chrome exited " + c)));
  setTimeout(() => bad(new Error("no DevTools URL")), 20000);
});
const ws = new WebSocket(wsUrl);
await new Promise((ok) => ws.addEventListener("open", ok, { once: true }));
let nextId = 1;
const pending = new Map(), waiters = [];
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) {
    const { ok, bad } = pending.get(msg.id); pending.delete(msg.id);
    msg.error ? bad(new Error(JSON.stringify(msg.error))) : ok(msg.result);
  } else if (msg.method) {
    for (const w of waiters.splice(0)) (w.method === msg.method ? w.ok(msg) : waiters.push(w));
  }
});
const send = (method, params = {}, sessionId) => new Promise((ok, bad) => {
  const id = nextId++; pending.set(id, { ok, bad }); ws.send(JSON.stringify({ id, method, params, sessionId }));
});
const once = (method) => new Promise((ok) => waiters.push({ method, ok }));

const { targetId } = await send("Target.createTarget", { url: "about:blank" });
const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
const S = (m, p) => send(m, p, sessionId);
await S("Page.enable");
await S("Runtime.enable");
await S("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
const q = new URLSearchParams({ data: pathToFileURL(resolve(args.data)).href, film: pathToFileURL(resolve(args.film)).href,
  macro: pathToFileURL(resolve(args.macro)).href, occ: pathToFileURL(resolve(args.occ)).href, pip: pathToFileURL(resolve(args.pip)).href });
const loaded = once("Page.loadEventFired");
await S("Page.navigate", { url: pathToFileURL(resolve(args.page)).href + "?" + q });
await loaded;
const evalAwait = async (expr) => {
  const r = await S("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 800));
  return r.result.value;
};
const n = await evalAwait("window.ready");
mkdirSync(args.out, { recursive: true });
const frames = args.frames ? args.frames.split(",").map(Number) : [...Array(n).keys()];
const t0 = Date.now();
let done = 0;
for (const i of frames) {
  const path = join(args.out, String(i).padStart(5, "0") + ".png");
  if (existsSync(path)) continue;
  const info = await evalAwait(`setFrame(${i})`);
  const shot = await S("Page.captureScreenshot", { format: "png", clip: { x: 0, y: 0, width: 1920, height: 1080, scale: 1 }, captureBeyondViewport: false });
  writeFileSync(path, Buffer.from(shot.data, "base64"));
  if (info.occ !== "1") console.error(`frame ${i}: no occluder depth`);
  done++;
  if (done % 100 === 0) console.log(JSON.stringify({ frame: i, done, s_per_frame: ((Date.now() - t0) / 1000 / done).toFixed(3) }));
}
const summary = { frames: done, total_frames: frames.length, seconds: (Date.now() - t0) / 1000, chrome: "/usr/bin/google-chrome --headless=new (raw CDP)" };
if (args.summary) writeFileSync(args.summary, JSON.stringify(summary, null, 1));
console.log(JSON.stringify(summary));
ws.close();
chrome.kill();
await new Promise((r) => setTimeout(r, 300));
rmSync(profile, { recursive: true, force: true });
