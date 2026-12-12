// 音量旋钮检查：node tools/voltest.mjs [url]
// 音量旋钮的快速检查：不改代码路径，只看它是否渲染、是否能改主增益。
import { spawn } from "node:child_process";
import fs from "node:fs"; import os from "node:os"; import path from "node:path";

const CHROME = process.env.CHROME || [
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
].find(p => { try { fs.accessSync(p); return true; } catch { return false; } });
const URL = process.argv[2] || "http://127.0.0.1:7383/";
const PORT = 9300 + Math.floor(Math.random() * 300);
const prof = fs.mkdtempSync(path.join(os.tmpdir(), "mrt-vol-"));
const sleep = ms => new Promise(r => setTimeout(r, ms));

const c = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${prof}`, "--no-first-run", "--disable-gpu", URL], { stdio: "ignore" });
let page;
for (let i = 0; i < 80; i++) {
  try {
    const l = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
    page = l.find(t => t.type === "page" && t.url.startsWith("http"));
    if (page) break;
  } catch {}
  await sleep(250);
}
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let id = 0; const pend = new Map(); const errs = [];
ws.addEventListener("message", e => {
  const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown")
    errs.push((m.params.exceptionDetails.exception?.description || "").slice(0, 120));
});
const send = (method, params = {}) => new Promise(res => {
  const i = ++id; pend.set(i, res); ws.send(JSON.stringify({ id: i, method, params }));
});
const ev = async expr => {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true });
  if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || "eval");
  return r.result.result.value;
};
await send("Runtime.enable");
await sleep(1800);
await ev(`document.querySelector('#langPick [data-pick="zh"]').click()`);
await sleep(400);

const out = await ev(`(async () => {
  const w = document.getElementById("volWrap");
  const r = w.getBoundingClientRect();
  const vol = document.getElementById("vol");
  const before = vol.value;
  vol.value = 160; vol.dispatchEvent(new Event("input", {bubbles:true}));
  const label = document.getElementById("vVol").textContent;
  const stored = localStorage.getItem("mrt3.vol");
  // 手动建一个主增益，验证接线
  const ac = ctx(); const m = master(ac);
  const g = m.gain.value;
  vol.value = 100; vol.dispatchEvent(new Event("input", {bubbles:true}));
  return { visible: r.width > 60 && r.height > 8, top: Math.round(r.top),
           before, label, stored, gainAfter160: g, gainNow: m.gain.value,
           inTopBar: !!w.closest("#top"), build: document.getElementById("build").textContent };
})()`);
console.log(JSON.stringify(out, null, 1));
console.log("JS 异常:", errs.length ? errs : "无");
ws.close(); c.kill(); process.exit(0);
