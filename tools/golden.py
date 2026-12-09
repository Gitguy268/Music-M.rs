"""Dump golden reference tensors from Google's MLX Magenta RT 3 (fp32).

Runs the upstream `magenta_rt` MLX model (Apache-2.0) in float32 and saves
per-stage outputs as .npy files. The Rust tests compare against these.

Usage (needs the upstream package and the downloaded weights):
  python -I tools/golden.py --home <dir with checkpoints/ resources/> \
      --audio <48 kHz stereo wav> --out <dir> [--frames 25]
"""

import argparse
import pathlib

import mlx.core as mx
import numpy as np

import sequence_layers.mlx as sl
from magenta_rt import paths
from magenta_rt import musiccoca
from magenta_rt.config import ROLE_NAMES, MUSICCOCA, INPUT_SPECTROSTREAM
from magenta_rt.mlx import depthformer, model, spectrostream, system
from magenta_rt.mlx import load_weights as lw
from magenta_rt.mlx.spectrostream import encode as ss_encode

CFG_SCALES = (1.4, 0.6, 3.6)  # musiccoca, audio, role
TOKEN_OFFSET = 7  # reserved tokens + dropout row


def build_fp32():
  exp = model.get_model_class('mrt3_base')()
  exp.compute_dtype = mx.float32
  cfg = system.MagentaRTSampler.Config(
      depthformer=exp.depthformer_config(),
      spectrostream=spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
          rvq_truncation_level=exp.spectrostream.rvq_truncation_level,
          use_unique_codes=False),
      int16_outputs=False,
  )
  sampler = cfg.make()
  original = lw.convert_to_bf16
  lw.convert_to_bf16 = lambda module: None
  lw.load_weights(sampler, paths.resolve_checkpoint('mrt3_base.safetensors'),
                  num_input_channels=exp.input_num_channels)
  lw.convert_to_bf16 = original
  return exp, sampler


def cond_frame(exp, style_tokens, audio_tokens, role):
  toks = list(style_tokens) + list(audio_tokens) + [role]
  toks = [t + TOKEN_OFFSET for t in toks]
  for scale, c in zip(CFG_SCALES, [c for c in exp.input_configs if c.cfg_scale_keys]):
    toks.append(system.discretize_cfg(scale, c.step, c.codebook_size - 1, c.cfg_min)
                + c.token_offset)
  return toks


class Recorder:
  """Wraps `step` of chosen layers and keeps their outputs per frame."""

  def __init__(self):
    self.frame = 0
    self.data = {}
    self.on = True

  def wrap(self, layer, name):
    original = layer.step

    def step(x, state, *args, **kwargs):
      y, new_state = original(x, state, *args, **kwargs)
      if self.on and self.frame < 3:
        mx.eval(y.values)
        self.data[f'f{self.frame}_{name}'] = np.array(y.values.astype(mx.float32))
      return y, new_state

    layer.step = step


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--home', required=True)
  ap.add_argument('--audio', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--frames', type=int, default=25)
  args = ap.parse_args()
  paths.set_magenta_home(args.home)
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  save = lambda name, a: np.save(out / f'{name}.npy', np.asarray(a))

  # --- MusicCoCa ---
  coca = musiccoca.MusicCoCa()
  for i, prompt in enumerate(['flute', 'disco funk', 'warm analog synth bass']):
    raw = coca.embed(prompt, use_mapper=False)
    mapped = coca.embed(prompt, use_mapper=True, seed=0)
    save(f'coca_text{i}_embed', raw)
    save(f'coca_text{i}_mapped', mapped)
    save(f'coca_text{i}_tokens', coca.tokenize(mapped))
    save(f'coca_text{i}_ids', np.array(coca._vocab.EncodeAsIds(prompt.lower())))
  wav = ss_encode.load_audio(args.audio)
  clip16 = coca.embed  # audio style path
  from magenta_rt import audio as mrt_audio
  emb_audio = coca.embed(mrt_audio.Waveform(wav[: 48000 * 10], 48000))
  save('coca_audio_embed', emb_audio)
  save('coca_audio_tokens', coca.tokenize(emb_audio))
  del clip16

  # --- SpectroStream encoder (production step encoder) ---
  n = args.frames
  wav = wav[48000 * 5: 48000 * 5 + (n + 1) * ss_encode.FRAME_SAMPLES]
  save('ss_input_wav', wav)
  fn, st = ss_encode.load_step_encoder()
  codes = ss_encode.encode_audio(wav, fn, st)
  save('ss_codes', codes)

  # --- LLM + decoder, fp32 ---
  exp, sampler = build_fp32()
  style = np.load(out / 'coca_text0_tokens.npy').tolist()
  style = style[:6] + [-1] * 6
  rec = Recorder()
  dec = sampler.layers[0].decoder
  enc = sampler.layers[0].encoder
  for i, l in enumerate(enc.body.layers):
    rec.wrap(l, f'enc_body{i}')
  for i, l in enumerate(enc.body.layers[2].layers):  # SLTransformer blocks
    rec.wrap(l, f'enc_block{i}')
  rec.wrap(dec.temporal_body, 'temporal_out')
  for i, l in enumerate(dec.temporal_body.layers[0].layers):
    rec.wrap(l, f'tmp_block{i}')
    for j, s in enumerate(l.layers):
      rec.wrap(s, f'tmp_block{i}_sub{j}')
  for i, l in enumerate(sampler.layers[1:], start=1):
    rec.wrap(l, f'sys_layer{i}')

  # Capture per-RVQ logits and samples.
  orig_sample = depthformer._sample_categorical_with_temperature
  logits_log = []

  def sample(logits, **kw):
    mx.eval(logits.values)
    logits_log.append(np.array(logits.values))
    return orig_sample(logits, **kw)

  depthformer._sample_categorical_with_temperature = sample

  constants = {'temperature': mx.array([1.0]), 'top_k': mx.array([30])}
  spec = sl.ChannelSpec(shape=(exp.input_num_channels,), dtype=mx.int32)
  state = sampler.get_initial_state(1, spec, training=False, constants=constants)
  frames, tokens, audio_out = [], [], []
  for f in range(n):
    rec.frame = f
    x = cond_frame(exp, style, codes[f, :8].tolist(), ROLE_NAMES.index('bass'))
    frames.append(x)
    seq = sl.Sequence(mx.array([[x]], dtype=mx.int32), mx.array([[True]]))
    y, state = sampler.step(seq, state, training=False, constants=constants)
    mx.eval(y.values)
    audio_out.append(np.array(y.values)[0])
    tokens.append(np.array(state[0][1].values)[0, 0])
  save('llm_frames', np.array(frames))
  save('llm_tokens', np.array(tokens))
  save('llm_logits', np.stack(logits_log).reshape(n, 12, -1))
  save('llm_audio', np.concatenate(audio_out, axis=0))
  for k, v in rec.data.items():
    save(k, v)
  print('saved', len(list(out.glob('*.npy'))), 'arrays to', out)


if __name__ == '__main__':
  main()
