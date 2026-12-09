// Music-M.rs worker. The page runs three: a GPU worker that makes tokens and
// two codec workers (left and right channel) that turn them into audio, joined
// by MessageChannels, so the GPU and two CPU cores work at the same time.
// In:  {type:'load', role:'gpu'|'codec', base, quant, text, ports, half}
//      base null: files come from the page instead: the worker posts {type:'need', id, path}
//      and the page answers {type:'file', id, bytes} (an ArrayBuffer) or {type:'file', id, error}.
//      gpu only: {type:'style', prompts} {type:'role', role} {type:'settings', settings}
//                {type:'input', pcm} {type:'generate', frames, seed} {type:'stop'}
// Out: {type:'progress', what, done, total} {type:'ready', role, adapter, format, roles}
//      gpu:   {type:'tokens-done', frames, gpuMs}   codec: {type:'audio', pcm, frame, decodeMs}
//      {type:'error', message}
import init, { MusicM } from './pkg/music_m_web.js';

let m = null;
let ports = [];
let half = -1;
let stopping = false;
let decodeTotal = 0;
let root = null; // URL of the model folder, or null when the page hands over the files
const CACHE = 'music-m-v1';
const asked = new Map();
let asks = 0;

function askPage(path) {
  return new Promise((resolve, reject) => {
    const id = ++asks;
    asked.set(id, { resolve, reject });
    postMessage({ type: 'need', id, path });
  });
}

const getFile = (path) => (root ? fetchBytes(root + path, path) : askPage(path));

async function fetchBytes(url, what) {
  const cache = 'caches' in self ? await caches.open(CACHE).catch(() => null) : null;
  let res = cache ? await cache.match(url) : null;
  const fromCache = !!res;
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  }
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = (fromCache ? res : res.clone()).body.getReader();
  const parts = [];
  let done = 0;
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    parts.push(value);
    done += value.length;
    postMessage({ type: 'progress', what, done, total });
  }
  if (!fromCache && cache) await cache.put(url, res).catch(() => {});
  const all = new Uint8Array(done);
  let o = 0;
  for (const p of parts) { all.set(p, o); o += p.length; }
  return all;
}

async function load({ role, base, quant, text, ports: ps, half: h, wasm }) {
  await init(wasm ? { module_or_path: wasm } : undefined);
  ports = ps;
  half = h ?? -1;
  root = base ? (base.endsWith('/') ? base : base + '/') : null;
  const codec = () => getFile('spectrostream/codec.safetensors');
  if (role === 'codec') {
    m = MusicM.codec_only();
    m.set_codec(await codec());
    m.reset_decoder(half);
    ports[0].onmessage = ({ data }) => {
      if (data.reset) { m.reset_decoder(half); decodeTotal = 0; return; }
      const t = performance.now();
      const pcm = m.decode(Int32Array.from(data.tokens));
      decodeTotal += performance.now() - t;
      postMessage({ type: 'audio', pcm, frame: data.frame, half, decodeMs: decodeTotal / (data.frame + 1) }, [pcm.buffer]);
    };
    postMessage({ type: 'ready', role });
    return;
  }
  m = await MusicM.create();
  const cfg = JSON.parse(new TextDecoder().decode(root ? new Uint8Array(await (await fetch(`${root}${quant}/config.json`)).arrayBuffer()) : await getFile(`${quant}/config.json`)));
  for (const f of cfg.files) m.add_weights(await getFile(`${quant}/${f}`));
  m.finish_weights(cfg.format, 42);
  m.set_codec(await codec()); // the encoder, for an input track
  if (text) {
    const mc = (f) => getFile(`musiccoca/${f}`);
    m.set_musiccoca(await mc('spm.model'), await mc('text_encoder.tflite'), await mc('pretrained_vector_quantizer.tflite'), await mc('mapper.tflite'));
  }
  postMessage({ type: 'ready', role, adapter: m.adapter(), format: cfg.format, roles: MusicM.roles() });
}

async function generate({ frames, seed }) {
  m.reset(seed ?? 42);
  for (const p of ports) p.postMessage({ reset: true });
  stopping = false;
  const t0 = performance.now();
  let f = 0;
  for (; f < frames && !stopping; f++) {
    const tokens = await m.next_tokens();
    const msg = { tokens: Array.from(tokens), frame: f };
    for (const p of ports) p.postMessage(msg);
  }
  postMessage({ type: 'tokens-done', frames: f, gpuMs: (performance.now() - t0) / Math.max(1, f) });
}

onmessage = async ({ data }) => {
  try {
    switch (data.type) {
      case 'file': {
        const a = asked.get(data.id);
        asked.delete(data.id);
        if (data.error) a?.reject(new Error(data.error)); else a?.resolve(new Uint8Array(data.bytes));
        break;
      }
      case 'load': await load(data); break;
      case 'style': postMessage({ type: 'style', tokens: Array.from(m.set_style_text(data.prompts)) }); break;
      case 'tokens': m.set_style_tokens(Int32Array.from(data.tokens)); break;
      case 'role': m.set_role(data.role || ''); break;
      case 'settings': m.set_settings(JSON.stringify(data.settings)); break;
      case 'input': postMessage({ type: 'input', frames: data.pcm ? m.set_input(data.pcm) : (m.clear_input(), 0) }); break;
      case 'generate': await generate(data); break;
      case 'stop': stopping = true; break;
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e?.message ?? e) });
  }
};
