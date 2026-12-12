// 浏览器端卡顿诊断：node tools/browsediag.mjs [secs] [port]
// 在「有 GPU、可见」的 Chrome 里跑真页面，每 250ms 采样一次：
//   sent/frames 增量（输入补帧爆发）、depthMs（排期深度）、late、每帧 ms。
// 目的：确认卡顿是「定时器被节流 → 补帧爆发 → 服务端过载」这条链，还是别的。
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const SECS = Number(process.argv[2] || 20);
const PORT = Number(process.argv[3] || 7383);
const CDP = 9345;
const URL = `http://127.0.0.1:${PORT}/`;
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "mrt-diag-"));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const headed = process.env.HEADED !== "0";

const chrome = spawn(CHROME, [
  ...(headed ? [] : ["--headless=new"]),
  `--remote-debugging-port=${CDP}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check",
  "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
  "--autoplay-policy=no-user-gesture-required",
  ...(process.env.CHROME_FLAGS ? process.env.CHROME_FLAGS.split(" ") : []),
  "--window-size=1280,900", URL,
], { stdio: "ignore" });

async function target() {
  for (let i = 0; i < 80; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${CDP}/json/list`);
      const p = (await r.json()).find(t => t.type === "page" && t.url.startsWith("http"));
      if (p) return p;
    } catch {}
    await sleep(250);
  }
  throw new Error("chrome did not come up");
}
const page = await target();
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let seq = 0;
const pending = new Map();
ws.addEventListener("message", ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
});
const send = (method, params = {}) => new Promise((res, rej) => {
  const id = ++seq; pending.set(id, m => m.error ? rej(new Error(method + ": " + JSON.stringify(m.error))) : res(m.result));
  ws.send(JSON.stringify({ id, method, params }));
});
const evalJs = async expr => {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || "eval failed");
  return r.result.value;
};
await send("Runtime.enable");
await sleep(1500);
await evalJs(`document.querySelector('#langPick [data-pick="zh"]')?.click()`);
await sleep(400);

// 给一个 30 秒的合成输入（正弦 + 噪声），避免依赖任何外部文件。
await evalJs(`(() => { const ac = new AudioContext({sampleRate:48000});
  const b = ac.createBuffer(2, 48000*30, 48000);
  for (let c=0;c<2;c++){ const d=b.getChannelData(c);
    for (let i=0;i<d.length;i++) d[i]=0.2*Math.sin(2*Math.PI*220*i/48000)+0.05*Math.random(); }
  S.source="file"; S.buf=b; S.total=Math.floor(b.length/1920); })()`);

// 采样探针：记录输入补帧的最大单次跳变、帧到达的最大间隔。
await evalJs(`(() => {
  window.__d = { maxBurst:0, maxGap:0, lastSent:S.sent, lastFrames:0, lastT:performance.now(), ticks:0 };
  setInterval(() => {
    const d = window.__d, now = performance.now();
    const burst = S.sent - d.lastSent; if (burst > d.maxBurst) d.maxBurst = burst;
    const gap = now - d.lastT; if (S.frames !== d.lastFrames) { if (gap > d.maxGap) d.maxGap = gap; d.lastT = now; d.lastFrames = S.frames; }
    d.lastSent = S.sent; d.ticks++;
  }, 100);
})()`);

await evalJs(`document.getElementById("btnRun").click()`);
console.log(`headed=${headed} playing ${SECS}s on ${URL}`);
console.log("t(s)  frames sent  depth  late  worst  ms/frame  hidden");
let last = { frames: 0, sent: 0 };
for (let t = 0; t < SECS * 4; t++) {
  await sleep(250);
  const s = await evalJs(`({frames:S.frames, sent:S.sent, depth:Math.round(S.depthMs||0), late:S.late,
    worst:Math.round(S.worst||0), ms:document.getElementById("stMs").textContent,
    hidden:document.hidden, vis:document.visibilityState, burst:window.__d.maxBurst, gap:Math.round(window.__d.maxGap)})`);
  if (t % 4 === 3) {
    console.log(`${((t + 1) / 4).toFixed(0).padStart(4)}  ${String(s.frames).padStart(6)} ${String(s.sent).padStart(5)}  ${String(s.depth).padStart(5)}  ${String(s.late).padStart(4)}  ${String(s.worst).padStart(5)}  ${s.ms.padStart(8)}  ${s.hidden ? "HIDDEN" : s.vis}`);
  }
  last = s;
}
const fin = await evalJs(`({frames:S.frames, sent:S.sent, late:S.late, worst:Math.round(S.worst||0),
  maxBurst:window.__d.maxBurst, maxGap:Math.round(window.__d.maxGap), ticks:window.__d.ticks,
  depth:Math.round(S.depthMs||0), ms:document.getElementById("stMs").textContent})`);
console.log("\nfinal:", JSON.stringify(fin));
console.log(`frames ${fin.frames} in ${SECS}s = ${(fin.frames / SECS * 40).toFixed(0)}% of realtime`);
console.log(`max input burst in one 100ms tick: ${fin.maxBurst} frames; max gap between output frames: ${fin.maxGap} ms`);

await evalJs(`document.getElementById("btnRun").click()`);
await sleep(500);
chrome.kill();
process.exit(0);
