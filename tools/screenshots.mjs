// Take README screenshots of Rex App with headless Chrome over the DevTools protocol.
// Usage: node tools/screenshots.mjs [baseUrl] [outDir]
// Needs Node 22+ (built-in WebSocket) and google-chrome / chromium on PATH.
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const base = process.argv[2] || "http://127.0.0.1:7860";
const out = process.argv[3] || "docs";
mkdirSync(out, { recursive: true });
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(process.env.CHROME || "google-chrome", ["--headless=new", "--no-sandbox", "--disable-gpu",
  `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "rex-app-chrome-"))}`,
  "--window-size=1440,1000", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function target() {
  for (let i = 0; i < 100; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
      const p = list.find((t) => t.type === "page");
      if (p) return p.webSocketDebuggerUrl;
    } catch {}
    await sleep(200);
  }
  throw new Error("chrome did not start");
}
const ws = new WebSocket(await target());
await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evalJs = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
async function shot(name, full = true) {
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: full });
  writeFileSync(join(out, name), Buffer.from(r.result.data, "base64"));
  console.log("wrote", join(out, name));
}
async function open(hash) {
  await send("Page.navigate", { url: `${base}/#${hash}` });
  await sleep(800);
  await send("Page.reload", { ignoreCache: true });
  await sleep(1500);
}
await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });

// Chat: generate from the trained checkpoint
await open("chat");
await evalJs(`(async () => { for (let i = 0; i < 50 && document.getElementById('c-ckpt').options.length < 2; i++) await new Promise(r => setTimeout(r, 100));
  const sel = document.getElementById('c-ckpt'); const o = [...sel.options].find(o => o.value === (window.SHOT_CKPT || 'my-notes')) || sel.options[1];
  if (o) { sel.value = o.value; sel.dispatchEvent(new Event('change')); }
  document.getElementById('c-prompt').value = 'The quick ';
  document.getElementById('c-temp').value = '0.5';
  document.getElementById('c-max').value = '120';
  document.getElementById('c-device').value = 'cpu';
  document.getElementById('c-go').click(); })()`);
await evalJs(`new Promise(r => { const t = setInterval(() => { if (document.getElementById('c-meta').textContent.startsWith('Done') || document.querySelector('#c-meta .err')) { clearInterval(t); r(1); } }, 200); setTimeout(() => { clearInterval(t); r(0); }, 120000); })`);
await sleep(500);
await shot("screenshot-chat.png");

// Train: loss chart, log, checkpoints
await open("train");
await evalJs(`document.getElementById('t-folder').value = ${JSON.stringify(process.env.SHOT_FOLDER || "")}; document.getElementById('t-ckpt').value = window.SHOT_CKPT || 'my-notes';`);
await sleep(2500);
await shot("screenshot-train.png");

await evalJs(`document.getElementById('t-preset').value = '8t'; document.getElementById('t-preset').dispatchEvent(new Event('change'));`);
await sleep(300);
await shot("screenshot-train-8t-warning.png");

await open("info");
await evalJs(`new Promise(r => { const t = setInterval(() => { if (!document.getElementById('i-raw').textContent.startsWith('Running')) { clearInterval(t); r(1); } }, 300); setTimeout(() => { clearInterval(t); r(0); }, 120000); })`);
await sleep(500);
await shot("screenshot-info.png");

await open("setup");
await sleep(1000);
await shot("screenshot-setup.png");

ws.close();
chrome.kill();
process.exit(0);
