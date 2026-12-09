"""Dumps MusicCoCa audio-path intermediates (resampled clip, features, raw
embedding) for the Rust port. Run after golden.py.

Usage: python -I tools/golden_coca_audio.py --home <dir> --audio <wav> --out <golden dir>
"""
import argparse
import pathlib

import numpy as np

from magenta_rt import audio as mrt_audio
from magenta_rt import musiccoca, paths
from magenta_rt.mlx.spectrostream import encode as ss_encode


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--home', required=True)
  ap.add_argument('--audio', required=True)
  ap.add_argument('--out', required=True)
  a = ap.parse_args()
  paths.set_magenta_home(a.home)
  out = pathlib.Path(a.out)
  coca = musiccoca.MusicCoCa()
  wav = ss_encode.load_audio(a.audio)[: 48000 * 10]
  np.save(out / 'coca_audio_in48.npy', np.asarray(wav, dtype=np.float32))
  w = mrt_audio.Waveform(wav, 48000).as_mono().resample(16000)
  clip = np.asarray(w.samples[:, 0], dtype=np.float32)
  np.save(out / 'coca_audio_in16.npy', clip)
  prep, enc = coca._audio_preprocessor, coca._music_encoder
  x = np.zeros((1, 160000), np.float32)
  x[0, : len(clip)] = clip[:160000]
  prep.set_tensor(prep.get_input_details()[0]['index'], x)
  prep.invoke()
  feats = prep.get_tensor(prep.get_output_details()[0]['index'])
  np.save(out / 'coca_audio_feats.npy', feats)
  print('dtype of loaded audio', np.asarray(wav).dtype, 'clip', clip.shape)


if __name__ == '__main__':
  main()
