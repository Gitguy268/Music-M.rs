// Music-M.rs demo page: drives worker.js and plays the result.
const $ = (id) => document.getElementById(id);
const HF = 'https://huggingface.co/Lucasgitguy-co/Music-M.rs/resolve/main/';
const params = new URLSearchParams(location.search);
$('base').value = params.get('base') || HF;

// Three workers: the GPU one makes tokens, two codec ones (left, right) turn them into audio.
const mk = () => new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const worker = mk();
const codecs = [mk(), mk()];
const channels = [new MessageChannel(), new MessageChannel()];
let ready = 0;
let expected = Infinity;
let received = 0;
let gpuMs = 0;
let decodeMs = 0;
let t0 = 0;
let chunks = [];
let trackPcm = null;
let busy = false;
const status = (t) => { $('status').textContent = t; };
const bar = (x) => { $('bar').firstElementChild.style.width = `${Math.round(100 * x)}%`; };

if (!navigator.gpu) status('This browser has no WebGPU, so the model cannot run here.');

const onmsg = ({ data }) => {
  switch (data.type) {
    case 'progress':
      status(`Downloading ${data.what}: ${(data.done / 1e6).toFixed(0)}${data.total ? ` of ${(data.total / 1e6).toFixed(0)}` : ''} MB`);
      if (data.total) bar(data.done / data.total);
      break;
    case 'ready':
      if (data.role === 'gpu') {
        for (const r of data.roles) $('role').append(new Option(r, r));
        readyInfo = `Ready on ${data.adapter}, weights ${data.format}.`;
      }
      if (++ready < 3) break;
      $('make').hidden = false;
      $('loadBtn').disabled = true;
      bar(0);
      status(readyInfo);
      break;
    case 'audio': {
      // Each codec worker fills one channel; the other is zeros, so the halves add.
      const prev = chunks[data.frame];
      if (!prev) { chunks[data.frame] = data.pcm; break; }
      for (let i = 0; i < prev.length; i++) prev[i] += data.pcm[i];
      received++;
      decodeMs = data.decodeMs;
      const total = Math.min(expected, Number($('seconds').value) * 25);
      const ms = (performance.now() - t0) / received;
      bar(received / total);
      status(`Frame ${received} of ${total}, ${ms.toFixed(0)} ms per 40 ms frame (${(ms / 40).toFixed(2)}x real time)`);
      if (received >= expected) finish();
      break;
    }
    case 'tokens-done':
      expected = data.frames;
      gpuMs = data.gpuMs;
      if (received >= expected) finish();
      break;
    case 'error':
      status(`Error: ${data.message}`);
      busy = false;
      $('loadBtn').disabled = ready >= 3;
      $('goBtn').disabled = false;
      $('stopBtn').disabled = true;
      break;
  }
};

worker.onmessage = onmsg;
for (const c of codecs) c.onmessage = onmsg;
let readyInfo = '';

$('loadBtn').onclick = () => {
  $('loadBtn').disabled = true;
  status('Starting…');
  const base = $('base').value.trim();
  codecs.forEach((c, h) => c.postMessage({ type: 'load', role: 'codec', base, half: h, ports: [channels[h].port2] }, [channels[h].port2]));
  const ports = channels.map((c) => c.port1);
  worker.postMessage({ type: 'load', role: 'gpu', base, quant: $('quant').value, text: true, ports }, ports);
};

// Any audio file → 48 kHz interleaved stereo.
async function decodeTrack(file) {
  const ctx = new OfflineAudioContext(2, 48000, 48000);
  const buf = await ctx.decodeAudioData(await file.arrayBuffer());
  const off = new OfflineAudioContext(2, Math.ceil(buf.duration * 48000), 48000);
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  const r = await off.startRendering();
  const l = r.getChannelData(0), rr = r.numberOfChannels > 1 ? r.getChannelData(1) : l;
  const out = new Float32Array(l.length * 2);
  for (let i = 0; i < l.length; i++) { out[2 * i] = l[i]; out[2 * i + 1] = rr[i]; }
  return out;
}

$('track').onchange = async () => {
  const f = $('track').files[0];
  trackPcm = f ? await decodeTrack(f) : null;
  if (trackPcm) $('seconds').value = Math.min(600, Math.ceil(trackPcm.length / 96000));
};

$('goBtn').onclick = () => {
  if (busy) return;
  busy = true;
  chunks = [];
  received = 0;
  expected = Infinity;
  t0 = performance.now();
  $('goBtn').disabled = true;
  $('stopBtn').disabled = false;
  $('player').hidden = true;
  $('save').hidden = true;
  const settings = {};
  for (const k of ['temperature', 'top_k', 'cfg_musiccoca', 'cfg_audio', 'cfg_role']) settings[k] = Number($(k).value);
  const prompt = $('prompt').value.trim();
  status(prompt ? 'Reading the style prompt…' : 'Starting…');
  worker.postMessage({ type: 'style', prompts: prompt ? [prompt] : [] });
  worker.postMessage({ type: 'role', role: $('role').value });
  worker.postMessage({ type: 'settings', settings });
  worker.postMessage({ type: 'input', pcm: trackPcm });
  worker.postMessage({ type: 'generate', frames: Number($('seconds').value) * 25, seed: Number($('seed').value) });
};

$('stopBtn').onclick = () => worker.postMessage({ type: 'stop' });

function finish() {
  if (!busy) return;
  busy = false;
  const ms = (performance.now() - t0) / Math.max(1, received);
  $('goBtn').disabled = false;
  $('stopBtn').disabled = true;
  const n = chunks.reduce((a, c) => a + (c ? c.length : 0), 0);
  const pcm = new Float32Array(n);
  let o = 0;
  for (const c of chunks) { if (c) { pcm.set(c, o); o += c.length; } }
  const mix = $('mix').checked && trackPcm;
  const wav = toWav(pcm, mix ? trackPcm : null);
  const url = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }));
  $('player').src = url;
  $('player').hidden = false;
  $('save').href = url;
  $('save').hidden = false;
  bar(1);
  status(`Done: ${(n / 96000).toFixed(1)} s of music at ${ms.toFixed(0)} ms per 40 ms frame, ${(ms / 40).toFixed(2)}x real time (GPU ${gpuMs.toFixed(0)} ms, decoder ${decodeMs.toFixed(0)} ms).`);
}

// Float samples (the model's range is about ±2) → 16-bit WAV, as upstream: gain 0.5.
function toWav(pcm, track) {
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + pcm.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, 48000, true);
  v.setUint32(28, 48000 * 4, true); v.setUint16(32, 4, true); v.setUint16(34, 16, true); str(36, 'data');
  v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    let s = 0.5 * pcm[i] + (track ? 0.5 * (track[i] ?? 0) : 0);
    s = Math.max(-1, Math.min(1, s));
    v.setInt16(44 + 2 * i, Math.round(s * 32767), true);
  }
  return buf;
}
