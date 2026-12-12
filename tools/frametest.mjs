// iframe 场景测试：node tools/frametest.mjs（需 serve 在 7383，且 web/live/_frame.html 可访问）
// 验证「页面被 iframe 嵌住时」的表现：横幅是否出现、点摄像头/麦克风是否给出人话。
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = process.env.CHROME || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const PORT = 9400 + Math.floor(Math.random() * 200);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "mrt-fr-"));
const URL = "http://127.0.0.1:7383/live/_frame.html";

const sleep = ms => new Promise(r => setTimeout(r, ms));
let fails = 0;
const check = (n, ok, d = "") => { if (!ok) fails++; console.log(`${ok ? "PASS" : "FAIL"}  ${n}${d ? "  · " + d : ""}`); };

const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${profile}`, "--no-first-run", "--disable-gpu",
  "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", URL], { stdio: "ignore" });

async function page() {
  for (let i = 0; i < 80; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const p = list.find(t => t.type === "page" && t.url.startsWith("http"));
      if (p) return p;
    } catch {}
    await sleep(250);
  }
  throw new Error("chrome did not start");
}
const p = await page();
const ws = new WebSocket(p.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener("open", r, { once: true }));
let seq = 0; const pending = new Map();
ws.addEventListener("message", e => { const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise((res, rej) => {
  const id = ++seq; pending.set(id, m => m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result));
  ws.send(JSON.stringify({ id, method, params })); });
const ev = async expr => {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || "eval error");
  return r.result.value;
};

await send("Runtime.enable");
await send("Page.enable");
await send("Page.navigate", { url: URL });
await sleep(2500);

// 语言弹窗在 iframe 里，先关掉
await ev(`document.getElementById("f").contentDocument.querySelector('#langPick [data-pick="zh"]').click()`);
await sleep(800);

const W = `document.getElementById("f").contentWindow`;
check("页面识别出自己在 iframe 里", await ev(`(() => { const w = ${W};
  try { return w.self !== w.top; } catch (e) { return true; } })()`));
check("自动弹出提示横幅", await ev(`${W}.document.getElementById("embedNote").classList.contains("on")`));
const bannerText = await ev(`${W}.document.getElementById("embedText").textContent`);
check("横幅说明是 iframe 权限问题", /iframe|标签页|标签/.test(bannerText), bannerText.slice(0, 40));
check("横幅有「在新标签页打开」按钮", await ev(`!!${W}.document.getElementById("embedOpen")`));

// 点麦克风：应给出人话，而不是静默
await ev(`${W}.document.getElementById("btnMicStart").click()`);
await sleep(1200);
const afterMic = await ev(`(${W}.document.getElementById("embedText").textContent)`);
check("点麦克风后横幅说明原因", /iframe|标签/.test(afterMic), afterMic.slice(0, 40));

// 勾摄像头
await ev(`${W}.document.getElementById("btnGear").click()`);
await ev(`(() => { const c = ${W}.document.getElementById("chkCam");
  c.checked = true; c.dispatchEvent(new (${W}.Event)("change")); })()`);
await sleep(1200);
const netText = await ev(`${W}.document.getElementById("net").textContent`);
check("摄像头失败不再是一串英文错误码", !/^camera:/.test(netText), netText);
check("摄像头失败时也有横幅提示",
  await ev(`${W}.document.getElementById("embedNote").classList.contains("on")`));

console.log(`\n${fails === 0 ? "全部通过" : fails + " 项失败"}`);
ws.close(); chrome.kill();
process.exit(fails ? 1 : 0);
