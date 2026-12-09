# Weight format

`music-m convert` turns Google's `mrt3_base.safetensors` (f32, JAX names) into
the files the Rust engines read. Each format folder (`f16/`, `q8/`, `q4/`) holds
`model.safetensors` (or shards `model-0000i-of-0000n.safetensors` plus
`model.safetensors.index.json`) and a `config.json`.

## Matrices

Every matrix is stored `[out][in]` (row-major, one output per row), so a
matrix-vector product reads each row front to back. The number of columns is
always a multiple of 32.

| format | tensors | value |
| --- | --- | --- |
| f16 | `name` F16 `[out, in]` | the weight |
| q8 | `name.q8` I8 `[out, in]`, `name.s` F16 `[out, in/32]` | `q / 127 * s` |
| q4 | `name.q4` U8 `[out, in/2]`, `name.s` F16 `[out, in/32]` | `(n - 8) * s` |

q4 blocks are 32 values in 16 bytes, read as four little-endian 32-bit
words. Word `k` holds elements `8k .. 8k+3` in the low nibbles of its four
bytes and elements `8k+4 .. 8k+7` in the high nibbles. A GPU unpacks four
values at once with `unpack4x8unorm(word & 0x0f0f0f0f)`. The q4 scale of
each block is chosen from 13 candidates around `max / -8` by least squared
error.

## Names

| name | shape | notes |
| --- | --- | --- |
| `cond.style` | `[12*1031, 768]` F16 | MusicCoCa token embeddings, row `token + 1031 * level` |
| `cond.style_dense` | `[3072, 768]` F16 | style branch projection |
| `cond.regular` | `[8448, 3072]` F16 | audio, role and guidance token embeddings |
| `enc.{i}.sa.*`, `enc.{i}.ff.*` | | encoder layer `i` (0..10) |
| `enc.ln.scale`, `enc.ln.bias` | `[3072]` F32 | encoder output layer norm |
| `embed` | `[12294, 3072]` | decoder token embedding (rows gathered, times sqrt(3072)) |
| `tmp.{i}.sa.*`, `tmp.{i}.ca.*`, `tmp.{i}.ff.*` | | temporal decoder layer `i` (0..10) |
| `dep.adapter` | `[1024, 3072]` | temporal to depth projection |
| `dep.{i}.sa.*`, `dep.{i}.ff.*` | | depth decoder layer `i` (0..6) |
| `dep.ln.scale`, `dep.ln.bias` | `[1024]` F32 | depth output layer norm |
| `dep.logits`, `dep.logits_bias` | `[12294, 1024]`, `[12294]` F32 | output head |

Inside a layer:

| name | shape | notes |
| --- | --- | --- |
| `sa.pre`, `sa.post` | `[model]` F32 | RMS norm scales around the sublayer |
| `sa.qkv` | `[3*H*D, model]` | query, key and value rows stacked, heads in order |
| `ca.q`, `ca.kv` | `[H*D, model]`, `[2*H*D, model]` | cross attention: query from the stream, key and value from the encoder output |
| `sa.o`, `ca.o` | `[model, H*D]` | output projection |
| `sa.sink`, `ca.sink` | `[H]` F32 | attention sink logits (encoder and temporal only) |
| `ff.pre`, `ff.post` | `[model]` F32 | RMS norm scales |
| `ff.w1`, `ff.b1` | `[hidden, model]`, `[hidden]` F32 | first layer (GELU, tanh form) |
| `ff.w2`, `ff.b2` | `[model, hidden]`, `[model]` F32 | second layer |

`H*D` is 24 x 128 in the encoder and temporal decoder, 8 x 128 in the depth
decoder. Conditioning tables stay F16 in every format because they are
gathered on the CPU.

## Codec

`spectrostream/codec.safetensors` holds Google's SpectroStream decoder and
encoder with the `params/` prefix removed. Convolution kernels are F16, and
biases and the first 12 RVQ codebooks (`quantizer/embedding`, `[12, 1024,
256]`) are F32.
