// 前端全控件测试：node tools/uitest.mjs（需先启动 music-m serve）
// 逐个点按前端控件的真浏览器测试：用 CDP 驱动 headless Chrome，
// 假麦克风/摄像头，逐项断言 DOM 与服务握手状态。
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const URL = process.env.UI_URL || "http://127.0.0.1:7383/";
const PORT = 9333;
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "mrt-ui-"));

const results = [];
let failures = 0;
const check = (name, ok, detail = "") => {
  results.push({ name, ok, detail });
  if (!ok) failures++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  · " + detail : ""}`);
};

const sleep = ms => new Promise(r => setTimeout(r, ms));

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
      const list = await r.json();
      const page = list.find(t => t.type === "page" && t.url.startsWith("http"));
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
const consoleErrors = [];
ws.addEventListener("message", ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === "Runtime.exceptionThrown")
    consoleErrors.push("exception: " + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error")
    consoleErrors.push("console.error: " + m.params.args.map(a => a.value ?? a.description).join(" "));
});
const send = (method, params = {}) => new Promise((res, rej) => {
  const id = ++seq; pending.set(id, m => m.error ? rej(new Error(method + ": " + JSON.stringify(m.error))) : res(m.result));
  ws.send(JSON.stringify({ id, method, params }));
});

async function evalJs(expr, awaitPromise = true) {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise, returnByValue: true, userGesture: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || "eval failed");
  return r.result.value;
}

await send("Runtime.enable");
await send("Page.enable");
await send("Page.navigate", { url: URL });
await sleep(1500);

/* ---------- 1. 语言选择 ---------- */
let pickerVisible = await evalJs(`!document.getElementById("langPick").classList.contains("hide")`);
check("首次打开弹出语言选择", pickerVisible);
await evalJs(`document.querySelector('#langPick [data-pick="zh"]').click()`);
await sleep(200);
check("点中文后弹窗关闭", await evalJs(`document.getElementById("langPick").classList.contains("hide")`));
check("界面文案切成中文", await evalJs(`document.documentElement.lang === "zh-CN"`));

/* ---------- 2. 服务握手 ---------- */
let ready = false;
for (let i = 0; i < 40; i++) {
  ready = await evalJs(`typeof S !== "undefined" && S.ready`);
  if (ready) break;
  await sleep(300);
}
check("与服务建立连接", ready, await evalJs(`document.getElementById("net").textContent`));
check("连上后 START 可用", await evalJs(`!document.getElementById("btnRun").disabled`));

/* ---------- 3. 预设列表 ---------- */
check("预设列表渲染 7 条", await evalJs(`document.querySelectorAll(".prow").length`) === 7);
const before = await evalJs(`document.getElementById("prompt").value`);
await evalJs(`document.querySelector('.prow[data-id="9"]').click()`);
await sleep(200);
const after = await evalJs(`document.getElementById("prompt").value`);
check("点预设 09 换了提示词", before !== after, after);
check("预设名同步更新", (await evalJs(`document.getElementById("pName").textContent`)).includes("民谣"),
  await evalJs(`document.getElementById("pName").textContent`));
check("选中态高亮", await evalJs(`document.querySelector('.prow[data-id="9"]').classList.contains("on")`));

/* ---------- 4. 声部开关 ---------- */
await evalJs(`document.getElementById("r_drums").click()`);
await sleep(150);
check("点 DRUMS 后 AUTO 关闭", !(await evalJs(`document.getElementById("r_auto").classList.contains("on")`)));
check("DRUMS 亮起", await evalJs(`document.getElementById("r_drums").classList.contains("on")`));
check("role 串为 drums", (await evalJs(`roleString()`)) === "drums", await evalJs(`roleString()`));
await evalJs(`document.getElementById("r_bass").click()`);
await sleep(150);
check("可叠加 BASS", (await evalJs(`roleString()`)) === "bass+drums", await evalJs(`roleString()`));
await evalJs(`document.getElementById("r_auto").click()`);
await sleep(150);
check("点 AUTO 回到 masked", (await evalJs(`roleString()`)) === "masked", await evalJs(`roleString()`));
check("AUTO 独占且其余熄灭",
  await evalJs(`!document.getElementById("r_drums").classList.contains("on")`));

/* ---------- 5. 滑块 ---------- */
await evalJs(`(() => { const el = document.getElementById("cfgStyle");
  el.value = "2.6"; el.dispatchEvent(new Event("input")); })()`);
await sleep(100);
check("风格强度滑块更新数值", (await evalJs(`document.getElementById("vStyle").textContent`)) === "2.6");
await evalJs(`(() => { const el = document.getElementById("off");
  el.value = "60"; el.dispatchEvent(new Event("input")); })()`);
check("延迟补偿滑块更新数值", (await evalJs(`document.getElementById("vOff").textContent`)) === "60");

/* ---------- 6. 设置抽屉 ---------- */
await evalJs(`document.getElementById("btnGear").click()`);
await sleep(120);
check("齿轮打开设置", await evalJs(`document.getElementById("gear").classList.contains("on")`));
await evalJs(`document.getElementById("btnGear").click()`);
await sleep(120);
check("再点关闭设置", !(await evalJs(`document.getElementById("gear").classList.contains("on")`)));

/* ---------- 7. 摄像头 ---------- */
await evalJs(`document.getElementById("btnGear").click()`);
await evalJs(`(() => { const c = document.getElementById("chkCam");
  c.checked = true; c.dispatchEvent(new Event("change")); })()`);
await sleep(1200);
check("勾选后摄像头画布出现",
  (await evalJs(`getComputedStyle(document.getElementById("camWrap")).display`)) !== "none");
check("video 拿到媒体流", await evalJs(`!!document.getElementById("cam").srcObject`));

/* ---------- 8. 麦克风 ---------- */
await evalJs(`document.getElementById("btnMicStart").click()`);
await sleep(1200);
const micState = await evalJs(`({ src: S.source, label: document.getElementById("stIn").textContent,
  hidden: document.getElementById("dropHint").classList.contains("hide") })`);
check("点麦克风切到 mic 源", micState.src === "mic", JSON.stringify(micState));
check("麦克风名字写进状态栏", micState.label && micState.label !== "—", micState.label);
check("麦克风成功后隐藏拖拽层", micState.hidden);

/* ---------- 9. 文件输入 ---------- */
await evalJs(`(() => {
  const sr = 48000, n = sr; // 1 秒
  const buf = new ArrayBuffer(44 + n * 4), v = new DataView(buf);
  const s = (o, x) => { for (let i = 0; i < x.length; i++) v.setUint8(o + i, x.charCodeAt(i)); };
  s(0,"RIFF"); v.setUint32(4,36+n*4,true); s(8,"WAVE"); s(12,"fmt ");
  v.setUint32(16,16,true); v.setUint16(20,1,true); v.setUint16(22,2,true);
  v.setUint32(24,sr,true); v.setUint32(28,sr*4,true); v.setUint16(32,4,true);
  v.setUint16(34,16,true); s(36,"data"); v.setUint32(40,n*4,true);
  for (let i = 0; i < n; i++) {
    const x = Math.round(Math.sin(2*Math.PI*440*i/sr) * 8000);
    v.setInt16(44 + i*4, x, true); v.setInt16(46 + i*4, x, true);
  }
  const f = new File([buf], "probe.wav", { type: "audio/wav" });
  const dt = new DataTransfer(); dt.items.add(f);
  const input = document.getElementById("file");
  input.files = dt.files;
  input.dispatchEvent(new Event("change"));
})()`);
await sleep(1500);
const fileState = await evalJs(`({ src: S.source, name: document.getElementById("stIn").textContent,
  ch: document.getElementById("stCh").textContent, total: S.total })`);
check("选文件后切到 file 源", fileState.src === "file", JSON.stringify(fileState));
check("文件名写进状态栏", fileState.name.includes("probe"), fileState.name);
check("声道识别正确", fileState.ch === "Stereo", fileState.ch);

/* ---------- 10. 播放 ---------- */
await evalJs(`document.getElementById("btnRun").click()`);
await sleep(3000);
const playState = await evalJs(`({ playing: S.playing, frames: S.frames,
  ms: document.getElementById("stMs").textContent, rtf: document.getElementById("stRtf").textContent,
  clock: document.getElementById("clock").textContent,
  inLen: S.inHist.length, outLen: S.outHist.length })`);
check("START 后进入播放态", playState.playing, JSON.stringify({ ...playState, inLen: undefined, outLen: undefined }));
check("收到音频帧", playState.frames > 20, "frames=" + playState.frames);
check("每帧耗时已更新", playState.ms.includes("ms"), playState.ms);
check("实时比已更新", playState.rtf.includes("×"), playState.rtf);
check("计时器在走", playState.clock !== "0:00", playState.clock);
check("输入波形有数据", playState.inLen > 0, "in=" + playState.inLen);
check("输出波形有数据", playState.outLen > 0, "out=" + playState.outLen);
check("播放中保存按钮禁用（避免导出未完成的会话）",
  await evalJs(`document.getElementById("btnSave").disabled`));

/* ---------- 11. 停止与保存 ---------- */
await evalJs(`document.getElementById("btnRun").click()`);
await sleep(600);
check("STOP 后退出播放态", !(await evalJs(`S.playing`)));
check("STOP 后按钮文案复位",
  (await evalJs(`document.getElementById("runText").textContent`)) === "START");
const recLen = await evalJs(`S.rec.length`);
check("停止后仍保留录音", recLen > 0, "frames=" + recLen);
const saveOk = await evalJs(`(() => { const b = document.getElementById("btnSave");
  return !b.disabled; })()`);
check("保存按钮可用", saveOk);

/* ---------- 12. 键盘 ---------- */
await evalJs(`document.body.focus(); document.body.dispatchEvent(new KeyboardEvent("keydown",{code:"Space",bubbles:true}))`);
await sleep(1200);
check("空格键可以开始", await evalJs(`S.playing`));
await evalJs(`document.body.dispatchEvent(new KeyboardEvent("keydown",{code:"Space",bubbles:true}))`);
await sleep(400);
check("空格键可以停止", !(await evalJs(`S.playing`)));

/* ---------- 13. 语言切换不能吃掉控件（回归） ---------- */
const gearCount = () => evalJs(`document.querySelectorAll("#gear input, #gear select").length`);
const n1 = await gearCount();
await evalJs(`(() => { const s = document.getElementById("lang");
  s.value = "en"; s.dispatchEvent(new Event("change")); })()`);
await sleep(200);
check("切到英文后设置面板控件还在", (await gearCount()) === n1, `${n1} → ${await gearCount()}`);
check("英文文案生效", (await evalJs(`document.documentElement.lang`)) === "en");
await evalJs(`(() => { const s = document.getElementById("lang");
  s.value = "zh"; s.dispatchEvent(new Event("change")); })()`);
await sleep(200);
check("切回中文控件仍在", (await gearCount()) === n1);
check("滑块仍可操作", await evalJs(`(() => { const el = document.getElementById("cfgLev");
  if (!el) return false; el.value = "6"; el.dispatchEvent(new Event("input"));
  return document.getElementById("vLev").textContent === "6"; })()`));

/* ---------- 14. 清空提示词 ---------- */
await evalJs(`document.getElementById("pClear").click()`);
await sleep(150);
check("点 ✕ 清空提示词", (await evalJs(`document.getElementById("prompt").value`)) === "");

/* ---------- 15. 无 JS 异常 ---------- */
check("全程无 JS 异常", consoleErrors.length === 0, consoleErrors.slice(0, 4).join(" | "));

console.log(`\n${results.length - failures}/${results.length} 通过`);
ws.close(); chrome.kill();
process.exit(failures ? 1 : 0);
