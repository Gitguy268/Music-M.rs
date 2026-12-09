"""Writes SentencePiece reference ids for tricky prompts (for the Rust port).

Usage: python -I tools/golden_spm.py <spm.model> <out.json>
"""
import json
import sys

import sentencepiece

CASES = [
    'flute', 'disco funk', 'warm analog synth bass', 'warm analog synth bass, 120 BPM!',
    '  lo-fi   hip hop  ', 'café jazz — late night', 'ｆｕｌｌ ｗｉｄｔｈ ｔｅｘｔ', 'mötley crüe style hair metal',
    '🎸 rock and roll 🥁', '古筝 and erhu', 'afro-cuban 6/8 percussion', "80's synthwave\tdrive",
    'ﬁ ligature ½ ①', 'k-pop', 'ambient drone (dark)', 'a', '',
]

sp = sentencepiece.SentencePieceProcessor()
sp.Load(sys.argv[1])
json.dump([[c, sp.EncodeAsIds(c.lower())] for c in CASES], open(sys.argv[2], 'w'), ensure_ascii=False)
