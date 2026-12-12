// 浏览器端 takeover 实测：node tools/takeovertest.mjs（需先启动 music-m serve）
// 先用一个普通连接占住模型并开始播放（模拟没关掉的旧标签），
// 再让真页面点 START，验证它能接管、被占的会话被踢、且输出正常。
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const URL = process.env.UI_URL || "http://127.0.0.1:7383/";
const PORT = 9334;
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "mrt-take-"));
const sleep = ms => new Promise(r => setTimeout(r, ms));

let failures = 0;
const check = (name, ok, detail = "") => {
  if (!ok) failures++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  · " + detail : ""}`);
};

/* ---------- 1. 占位会话：普通连接 + start + 持续输入 ---------- */
let kicked = false, holderFrames = 0, holderTimer = null;
const holder = new WebSocket(`ws://127.0.0.1:7383/v1/music/live`);
holder.onopen = () => {
  holder.send(JSON.stringify({ type: "config", prompt: ["flute"], role: "bass", seed: 42 }));
  setTimeout(() => {
    holder.send(JSON.stringify({ type: "start" }));
    holderTimer = setInterval(() => holder.send(new Float32Array(1920 * 2).buffer), 40);
  }, 400);
};
holder.onmessage = ev => {
  if (typeof ev.data === "string") {
    const m = JSON.parse(ev.data);
    if (m.type === "error" && /took over/.test(m.message || "")) { kicked = true; clearInterval(holderTimer); }
  } else holderFrames++;
};
holder.onerror = e => console.log("holder error:", e.message || e.type);
await sleep(2500);
check("占位会话已在播放", holderFrames > 0, `${holderFrames} 帧`);

/* ---------- 2. 真页面 ---------- */
const chrome = spawn(CHROME, [
  "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-gpu",
  "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
  "--autoplay-policy=no-user-gesture-required",
  "--window-size=1280,900", URL
], { stdio: "ignore" });

async function targets() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/list`);
      const page = (await r.json()).find(t => t.type === "page" && t.url.startsWith("http"));
      if (page) return page;
    } catch {}
    await sleep(250);
  }
  throw new Error("chrome did not come up");
}
const page = await targets();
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
async function evalJs(expr) {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || "eval failed");
  return r.result.value;
}
await send("Runtime.enable");
await send("Page.enable");
await send("Page.navigate", { url: URL });
await sleep(1500);
await evalJs(`document.querySelector('#langPick [data-pick="zh"]')?.click()`);
await sleep(500);

const net0 = await evalJs(`document.getElementById("net").textContent`);
check("服务被占用时页面显示占用而不是 offline", /占用/.test(net0), net0);

// 给页面一个输入源（1 秒静音），这样点 START 就能进入播放。
await evalJs(`(() => { const ac = new AudioContext({sampleRate:48000});
  S.source = "file"; S.buf = ac.createBuffer(2, 48000, 48000); S.total = 25; })()`);
await evalJs(`document.getElementById("btnRun").click()`);
await sleep(3500);
const a = await evalJs(`({playing:S.playing, frames:S.frames, late:S.late, worst:S.worst, net:document.getElementById("net").textContent})`);
await sleep(3500);
const b = await evalJs(`({playing:S.playing, frames:S.frames, late:S.late, worst:S.worst, net:document.getElementById("net").textContent})`);
check("点 START 后接管并开始播放", b.playing === true && b.frames > 20, JSON.stringify(b));
check("占位会话被踢", kicked === true);
// 接管那一瞬间要重建 encoder、解码线程并 reset 模型，头几帧必然慢一拍；
// 真正要看的是稳态。
check("接管后的稳态输出无迟到", (b.late - a.late) === 0,
  `启动期 ${a.late} 帧迟到 (worst ${Number(a.worst).toFixed(0)}ms)，稳态 ${b.late - a.late} 帧迟到 / ${b.frames - a.frames} 帧`);

// 再点一次 STOP，确认能正常释放模型。
await evalJs(`document.getElementById("btnRun").click()`);
await sleep(600);
const st2 = await evalJs(`({playing:S.playing, net:document.getElementById("net").textContent})`);
check("STOP 后释放模型", st2.playing === false, JSON.stringify(st2));
const busy = await (await fetch("http://127.0.0.1:7383/v1/status")).json();
check("服务回到空闲", busy.busy === false, JSON.stringify(busy));

chrome.kill();
console.log(failures ? `\n${failures} FAILED` : "\nall passed");
process.exit(failures ? 1 : 0);
