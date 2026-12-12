// 长时间播放稳定性测试：node tools/longplay.mjs [url] [秒数]
// 长时间播放测试：在真浏览器里循环播放 40 秒，每 2 秒采样一次状态。
// 用法：node longplay.mjs [url] [秒数]
import { spawn } from "node:child_process";
import fs from "node:fs"; import os from "node:os"; import path from "node:path";

const CHROME = process.env.CHROME || [
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
].find(p => { try { fs.accessSync(p); return true; } catch { return false; } });
const URL = process.argv[2] || "http://127.0.0.1:7385/";
const SECS = +(process.argv[3] || 40);
const PORT = 9100 + Math.floor(Math.random() * 300);
const prof = fs.mkdtempSync(path.join(os.tmpdir(), "mrt-lp-"));
const sleep = ms => new Promise(r => setTimeout(r, ms));

const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${prof}`, "--no-first-run", "--disable-gpu",
  "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
  URL], { stdio: "ignore" });

let page;
for (let i = 0; i < 80; i++) {
  try {
    const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
    page = list.find(t => t.type === "page" && t.url.startsWith("http"));
    if (page) break;
  } catch {}
  await sleep(250);
}
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let id = 0; const pend = new Map();
ws.addEventListener("message", e => {
  const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); }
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
await sleep(2000);

await ev(`document.querySelector('#langPick [data-pick="zh"]').click()`);
await sleep(400);

// 造一段 4 秒的输入，循环播放
await ev(`(() => {
  const sr = 48000, n = sr * 4;
  const b = new ArrayBuffer(44 + n * 4), v = new DataView(b);
  const s = (o, x) => { for (let i = 0; i < x.length; i++) v.setUint8(o + i, x.charCodeAt(i)); };
  s(0, "RIFF"); v.setUint32(4, 36 + n * 4, true); s(8, "WAVE"); s(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 4, true); v.setUint16(32, 4, true);
  v.setUint16(34, 16, true); s(36, "data"); v.setUint32(40, n * 4, true);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const x = Math.round((Math.sin(2*Math.PI*220*t) * 0.5 + Math.sin(2*Math.PI*330*t) * 0.3) * 8000);
    v.setInt16(44 + i*4, x, true); v.setInt16(46 + i*4, x, true);
  }
  const f = new File([b], "loop.wav", { type: "audio/wav" });
  const dt = new DataTransfer(); dt.items.add(f);
  const inp = document.getElementById("file"); inp.files = dt.files;
  inp.dispatchEvent(new Event("change"));
})()`);
await sleep(1200);
await ev(`(() => { const b=document.getElementById("btnLoop"); if(!b.classList.contains("on")) b.click(); })()`);
await ev(`document.getElementById("btnRun").click()`);

// 等真正开始
for (let i = 0; i < 60; i++) { if (await ev(`S.frames > 3`)) break; await sleep(400); }

const rows = [];
const t0 = Date.now();
while ((Date.now() - t0) / 1000 < SECS) {
  await sleep(2000);
  const r = await ev(`({ f: S.frames, late: S.late, worst: Math.round(S.worst),
    depth: Math.round(S.depthMs), lead: S.lead, shift: S.leadShift,
    under: S.underruns, ms: document.getElementById("stMs").textContent })`);
  rows.push(r);
  process.stdout.write(`  ${((Date.now()-t0)/1000).toFixed(0)}s  frames=${r.f}  late=${r.late}  worst=${r.worst}ms  depth=${r.depth}ms  lead=${r.lead}+${r.shift}  ms=${r.ms}\n`);
}
const last = rows[rows.length - 1];
const bad = rows.filter(r => r.depth < 40).length;
console.log(`\n汇总：${SECS}s 共 ${last.f} 帧，迟到 ${last.late}，最差 ${last.worst}ms，`
  + `末态余量 ${last.depth}ms（lead ${last.lead}+${last.shift}），余量不足 40ms 的采样 ${bad}/${rows.length}`);
ws.close(); chrome.kill(); process.exit(0);
