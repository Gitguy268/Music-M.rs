//! SentencePiece unigram tokenizer in plain Rust: reads `spm.model`, applies
//! the precompiled NFKC charsmap, whitespace rules and byte fallback the way
//! google/sentencepiece (Apache-2.0) does.

use anyhow::{Result, bail, ensure};
use std::collections::HashMap;

fn varint(b: &[u8], p: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        ensure!(*p < b.len(), "truncated varint");
        let byte = b[*p];
        *p += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("varint too long")
}

/// Calls `f(field, wire, value_bytes_or_varint)` for each protobuf field.
fn fields(b: &[u8], mut f: impl FnMut(u64, &[u8], u64)) -> Result<()> {
    let mut p = 0;
    while p < b.len() {
        let key = varint(b, &mut p)?;
        let (field, wire) = (key >> 3, key & 7);
        match wire {
            0 => {
                let v = varint(b, &mut p)?;
                f(field, &[], v);
            }
            1 => {
                f(field, &b[p..p + 8], 0);
                p += 8;
            }
            2 => {
                let n = varint(b, &mut p)? as usize;
                f(field, &b[p..p + n], 0);
                p += n;
            }
            5 => {
                f(field, &b[p..p + 4], 0);
                p += 4;
            }
            w => bail!("protobuf wire type {w}"),
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Normal,
    Unknown,
    Control,
    User,
    Unused,
    Byte,
}

pub struct Spm {
    pieces: Vec<(String, f32, Kind)>,
    lookup: HashMap<String, usize>,
    max_len: usize,
    unk_id: usize,
    unk_score: f32,
    max_score: f32,
    byte_ids: Vec<usize>,
    byte_fallback: bool,
    add_dummy_prefix: bool,
    remove_extra_ws: bool,
    escape_ws: bool,
    trie: Vec<u32>,
    normalized: Vec<u8>,
}

impl Spm {
    pub fn from_bytes(b: &[u8]) -> Result<Self> {
        let mut pieces = Vec::new();
        let mut trainer = Vec::new();
        let mut normalizer = Vec::new();
        fields(b, |f, v, _| match f {
            1 => pieces.push(v.to_vec()),
            2 => trainer = v.to_vec(),
            3 => normalizer = v.to_vec(),
            _ => {}
        })?;
        let mut parsed = Vec::with_capacity(pieces.len());
        for p in &pieces {
            let (mut s, mut score, mut ty) = (String::new(), 0.0f32, 1u64);
            fields(p, |f, v, n| match f {
                1 => s = String::from_utf8_lossy(v).into_owned(),
                2 => score = f32::from_le_bytes(v.try_into().unwrap_or([0; 4])),
                3 => ty = n,
                _ => {}
            })?;
            let kind = match ty {
                2 => Kind::Unknown,
                3 => Kind::Control,
                4 => Kind::User,
                5 => Kind::Unused,
                6 => Kind::Byte,
                _ => Kind::Normal,
            };
            parsed.push((s, score, kind));
        }
        let (mut model_type, mut byte_fallback, mut unk_id) = (1u64, false, 0u64);
        fields(&trainer, |f, _, n| match f {
            3 => model_type = n,
            35 => byte_fallback = n != 0,
            40 => unk_id = n,
            _ => {}
        })?;
        ensure!(
            model_type == 1,
            "only unigram SentencePiece models are supported"
        );
        let (mut charsmap, mut add_dummy_prefix, mut remove_extra_ws, mut escape_ws) =
            (Vec::new(), true, true, true);
        fields(&normalizer, |f, v, n| match f {
            2 => charsmap = v.to_vec(),
            3 => add_dummy_prefix = n != 0,
            4 => remove_extra_ws = n != 0,
            5 => escape_ws = n != 0,
            _ => {}
        })?;
        let (trie, normalized) = if charsmap.len() >= 4 {
            let n = u32::from_le_bytes(charsmap[..4].try_into().unwrap()) as usize;
            let trie = charsmap[4..4 + n]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            (trie, charsmap[4 + n..].to_vec())
        } else {
            (Vec::new(), Vec::new())
        };
        let mut lookup = HashMap::new();
        let mut max_len = 1;
        let (mut min_score, mut max_score) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut byte_ids = vec![usize::MAX; 256];
        for (i, (s, score, kind)) in parsed.iter().enumerate() {
            match kind {
                Kind::Normal | Kind::User => {
                    lookup.insert(s.clone(), i);
                    max_len = max_len.max(s.len());
                    if *kind == Kind::Normal {
                        min_score = min_score.min(*score);
                        max_score = max_score.max(*score);
                    }
                }
                Kind::Byte => {
                    if let Some(v) = s
                        .strip_prefix("<0x")
                        .and_then(|h| h.strip_suffix('>'))
                        .and_then(|h| u8::from_str_radix(h, 16).ok())
                    {
                        byte_ids[v as usize] = i;
                    }
                }
                _ => {}
            }
        }
        Ok(Self {
            pieces: parsed,
            lookup,
            max_len,
            unk_id: unk_id as usize,
            unk_score: min_score - 10.0,
            max_score,
            byte_ids,
            byte_fallback,
            add_dummy_prefix,
            remove_extra_ws,
            escape_ws,
            trie,
            normalized,
        })
    }

    pub fn piece(&self, id: usize) -> &str {
        &self.pieces[id].0
    }

    /// Longest charsmap rule at the start of `s`: (matched bytes, replacement).
    fn charsmap(&self, s: &[u8]) -> Option<(usize, &[u8])> {
        if self.trie.is_empty() {
            return None;
        }
        let offset = |u: u32| ((u >> 10) << ((u & (1 << 9)) >> 6)) as usize;
        let label = |u: u32| u & ((1 << 31) | 0xff);
        let has_leaf = |u: u32| (u >> 8) & 1 == 1;
        let value = |u: u32| (u & ((1 << 31) - 1)) as usize;
        let mut pos = 0usize;
        let mut unit = self.trie[pos];
        pos ^= offset(unit);
        let mut best = None;
        for (i, &c) in s.iter().enumerate() {
            if c == 0 {
                break;
            }
            pos ^= c as usize;
            unit = *self.trie.get(pos)?;
            if label(unit) != c as u32 {
                break;
            }
            pos ^= offset(unit);
            if has_leaf(unit) {
                let v = value(self.trie[pos]);
                let end = self.normalized[v..]
                    .iter()
                    .position(|&b| b == 0)
                    .map_or(self.normalized.len(), |e| v + e);
                best = Some((i + 1, &self.normalized[v..end]));
            }
        }
        best
    }

    pub fn normalize(&self, text: &str) -> String {
        let input = text.as_bytes();
        let mut out = String::new();
        let space = if self.escape_ws { "\u{2581}" } else { " " };
        if self.add_dummy_prefix {
            out.push_str(space);
        }
        let mut prev_space = self.remove_extra_ws;
        let mut p = 0;
        while p < input.len() {
            let (n, piece): (usize, String) = match self.charsmap(&input[p..]) {
                Some((n, rep)) => (n, String::from_utf8_lossy(rep).into_owned()),
                None => {
                    let ch = text[p..].chars().next().unwrap();
                    (ch.len_utf8(), ch.to_string())
                }
            };
            p += n;
            for ch in piece.chars() {
                if ch == ' ' {
                    if self.remove_extra_ws && prev_space {
                        continue;
                    }
                    out.push_str(space);
                    prev_space = true;
                } else {
                    out.push(ch);
                    prev_space = false;
                }
            }
        }
        if self.remove_extra_ws {
            while out.ends_with(space) {
                out.truncate(out.len() - space.len());
            }
        }
        out
    }

    /// Token ids (no BOS/EOS).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let s = self.normalize(text);
        let bounds: Vec<usize> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
        let n = bounds.len() - 1;
        let mut best = vec![(f32::NEG_INFINITY, usize::MAX, usize::MAX); n + 1];
        best[0].0 = 0.0;
        for a in 0..n {
            if best[a].0 == f32::NEG_INFINITY {
                continue;
            }
            let mut single = false;
            for b in a + 1..=n {
                if bounds[b] - bounds[a] > self.max_len {
                    break;
                }
                if let Some(&id) = self.lookup.get(&s[bounds[a]..bounds[b]]) {
                    let (_, score, kind) = &self.pieces[id];
                    let score = if *kind == Kind::User {
                        (bounds[b] - bounds[a]) as f32 * self.max_score - 0.1
                    } else {
                        *score
                    };
                    let cand = best[a].0 + score;
                    if best[b].1 == usize::MAX || cand > best[b].0 {
                        best[b] = (cand, a, id);
                    }
                    single |= b == a + 1;
                }
            }
            if !single {
                let cand = best[a].0 + self.unk_score;
                if best[a + 1].1 == usize::MAX || cand > best[a + 1].0 {
                    best[a + 1] = (cand, a, self.unk_id);
                }
            }
        }
        let mut path = Vec::new();
        let mut b = n;
        while b > 0 {
            let (_, a, id) = best[b];
            path.push((a, b, id));
            b = a;
        }
        path.reverse();
        let mut ids = Vec::new();
        for (a, b, id) in path {
            if id == self.unk_id && self.byte_fallback {
                ids.extend(
                    s[bounds[a]..bounds[b]]
                        .bytes()
                        .map(|byte| self.byte_ids[byte as usize]),
                );
            } else {
                ids.push(id);
            }
        }
        ids
    }
}
