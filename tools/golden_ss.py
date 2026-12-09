"""Dump golden SpectroStream tensors from Google's MLX model (fp32).

Steps the SpectroStream decoder over the tokens saved by `golden.py` and
records the output of every decoder block; also runs the MLX layer encoder
on the saved input clip.

Usage:
  python -I tools/golden_ss.py --home <dir> --golden <dir from golden.py>
"""

import argparse
import pathlib

import mlx.core as mx
import numpy as np

import sequence_layers.mlx as sl
from magenta_rt import paths
from magenta_rt.mlx import spectrostream
from magenta_rt.mlx.spectrostream import load_weights as ssw


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--home', required=True)
  ap.add_argument('--golden', required=True)
  ap.add_argument('--frames', type=int, default=8)
  args = ap.parse_args()
  paths.set_magenta_home(args.home)
  out = pathlib.Path(args.golden)
  save = lambda name, a: np.save(out / f'{name}.npy', np.asarray(a))

  cfg = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(rvq_truncation_level=12)
  ss = spectrostream.SpectroStream(cfg)
  ssw.load_spectrostream_weights(
      ss, paths.resolve_checkpoint('mrt3_base.safetensors'),
      encoder_path=str(paths.spectrostream_dir() / 'encoder.safetensors'))

  dec = ss.embeddings_to_waveform_layer.layers[0]
  istft = ss.embeddings_to_waveform_layer.layers[1]
  frame = [0]
  data = {}

  def wrap(layer, name):
    original = layer.step

    def step(x, state, *a, **k):
      y, s = original(x, state, *a, **k)
      if frame[0] < 4:
        mx.eval(y.values)
        data[f'ss_f{frame[0]}_{name}'] = np.array(y.values)
        data[f'ss_f{frame[0]}_{name}_mask'] = np.array(y.mask)
      return y, s

    layer.step = step

  for i, l in enumerate(dec.layers):
    wrap(l, f'dec{i}')
  group = dec.layers[5]
  inner = [v for v in group.children().values() if hasattr(v, 'layers')][0]
  for i, l in enumerate(inner.layers):
    wrap(l, f'grp{i}')
  wrap(istft, 'istft')

  tokens = np.load(out / 'llm_tokens.npy')  # full-vocab ids
  codes = (tokens - 6) % 1024
  n = min(args.frames, len(codes))
  save('ss_dec_codes', codes[:n])
  emb_state = ss.quantizer.codes_to_embeddings_layer.get_initial_state(
      1, sl.ChannelSpec(shape=[12], dtype=mx.int32), training=False)
  spec = sl.ChannelSpec(shape=[256], dtype=mx.float32)
  st_dec = dec.get_initial_state(1, spec, training=False)
  spec2 = dec.get_output_spec(spec)
  st_istft = istft.get_initial_state(1, spec2, training=False)
  wave = []
  for f in range(n):
    frame[0] = f
    c = sl.Sequence(mx.array(codes[f][None, None], dtype=mx.int32), mx.array([[True]]))
    e, emb_state = ss.quantizer.codes_to_embeddings_layer.step(c, emb_state, training=False)
    if f < 4:
      data[f'ss_f{f}_embed'] = np.array(e.values)
    y, st_dec = dec.step(e, st_dec, training=False)
    w, st_istft = istft.step(y, st_istft, training=False)
    mx.eval(w.values)
    wave.append(np.array(w.values)[0])
  save('ss_dec_wave', np.concatenate(wave))
  for k, v in data.items():
    save(k, v)

  # Layer encoder on the saved clip (for the encoder port).
  wav = np.load(out / 'ss_input_wav.npy')
  x = sl.Sequence(mx.array(wav[None]), mx.ones((1, wav.shape[0]), dtype=mx.bool_))
  spec_l = ss.stft.layer(x, training=False)
  emb_l = ss.waveform_to_embeddings_layer.layer(x, training=False)
  mx.eval(spec_l.values, emb_l.values)
  save('ss_enc_stft', np.array(spec_l.values)[0])
  save('ss_enc_embed', np.array(emb_l.values)[0])
  codes_l = ss.waveform_to_codes_layer.layer(x, training=False)
  mx.eval(codes_l.values)
  save('ss_enc_layer_codes', np.array(codes_l.values)[0])
  print('saved SpectroStream arrays to', out)


if __name__ == '__main__':
  main()
