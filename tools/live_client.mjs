// Live-mode check for `music-m serve`: streams a 48 kHz 16-bit stereo WAV in real
// time, records what comes back, and counts late frames (underruns).
//   node tools/live_client.mjs input.wav out.wav [seconds] [port]
import fs from 'node:fs';

const [inPath, outPath, secs = '20', port = '7383', takeover = ''] = process.argv.slice(2);
const wav = fs.readFileSync(inPath);
let o = 12, data = null, ch = 2;
while (o < wav.length) {
  const id = wav.toString('ascii', o, o + 4), n = wav.readUInt32LE(o + 4);
  if (id === 'fmt ') ch = wav.readUInt16LE(o + 10);
  if (id === 'data') { data = wav.subarray(o + 8, o + 8 + n); break; }
  o += 8 + n + (n & 1);
}
const frames = Math.min(Number(secs) * 25, Math.floor(data.length / (2 * ch) / 1920));
const ws = new WebSocket(`ws://127.0.0.1:${port}/v1/music/live${takeover ? '?takeover=1' : ''}`);
ws.binaryType = 'arraybuffer';
const out = [];
let t0 = 0, late = 0, worst = 0, sentIn = 0, timer = null;
const BUFFER_MS = 200; // the player's buffer: audio may arrive this late before it is heard

ws.onerror = (e) => console.error('socket error:', e.message || e.type || e);
ws.onclose = (e) => { if (out.length < frames) console.error(`socket closed early: ${e.code} ${e.reason}, got ${out.length}/${frames} frames`); };
// A refused/stalled session must not hang forever with no output.
setTimeout(() => {
  console.error(`timeout: got ${out.length}/${frames} frames`);
  process.exit(1);
}, (Number(secs) + 20) * 1000).unref?.();

ws.onmessage = (ev) => {
  if (typeof ev.data === 'string') {
    const m = JSON.parse(ev.data);
    if (m.type === 'ready') {
      console.log('ready:', m.model, m.format, m.adapter);
      ws.send(JSON.stringify({ type: 'config', prompt: ['flute'], role: 'bass', seed: 42 }));
      setTimeout(begin, 2500); // let the style prompt be read first
    } else if (m.type !== 'stats') console.log(m);
    else console.log(`stats: frame ${m.frame}, ${m.ms_per_frame.toFixed(1)} ms/frame on the GPU${m.behind ? ', behind' : ''}`);
    return;
  }
  const i = out.length;
  out.push(new Float32Array(ev.data));
  // Frame i is heard at t0 + BUFFER_MS + 40 i.
  const lateBy = performance.now() - (t0 + BUFFER_MS + 40 * i);
  if (lateBy > 0) { late++; worst = Math.max(worst, lateBy); }
  if (out.length >= frames) finish();
};

function begin() {
  ws.send(JSON.stringify({ type: 'start' }));
  t0 = performance.now();
  // Send the input track in 40 ms pieces, on time.
  timer = setInterval(() => {
    const due = Math.floor((performance.now() - t0) / 40) + 1;
    while (sentIn < Math.min(due, frames)) {
      const f = new Float32Array(1920 * 2);
      for (let k = 0; k < 1920; k++) for (let c = 0; c < 2; c++) {
        const s = data.readInt16LE(((sentIn * 1920 + k) * ch + Math.min(c, ch - 1)) * 2);
        f[2 * k + c] = s / 32768;
      }
      ws.send(f.buffer);
      sentIn++;
    }
  }, 10);
}

function finish() {
  clearInterval(timer);
  ws.send(JSON.stringify({ type: 'stop' }));
  ws.close();
  const n = out.length * 3840;
  const b = Buffer.alloc(44 + n * 2);
  b.write('RIFF', 0); b.writeUInt32LE(36 + n * 2, 4); b.write('WAVEfmt ', 8); b.writeUInt32LE(16, 16);
  b.writeUInt16LE(1, 20); b.writeUInt16LE(2, 22); b.writeUInt32LE(48000, 24); b.writeUInt32LE(192000, 28);
  b.writeUInt16LE(4, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(n * 2, 40);
  let p = 44;
  for (const f of out) for (const x of f) { b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, 0.5 * x)) * 32767), p); p += 2; }
  fs.writeFileSync(outPath, b);
  console.log(`${out.length} frames (${(out.length / 25).toFixed(1)} s); late with a ${BUFFER_MS} ms buffer: ${late}, worst ${worst.toFixed(0)} ms`);
  process.exit(late ? 1 : 0);
}
