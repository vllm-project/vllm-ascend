# Qwen3.5 MXFP8 QFA prefill and output gate

## Description

On Ascend 950, `prepare_qwen_qfa` consumes a packed BF16 projection in a single launch.
It gathers interleaved MRoPE positions, adds the RMSNorm weight offset, rotates Q/K,
extracts the gate, computes 32-channel MX scales, and writes K, K scales and V into
the owned PA_NZ slots. V scales remain static. QFA itself stays outside this operator.
`finish_qwen_qfa` rounds sigmoid to BF16 before multiplying the attention result.

## Parameters

For T tokens and local (Q, KV) heads (H, K), x is [T, 512*(H+K)] with per-head
[query, gate] followed by all keys and all values. qw and kw are raw BF16 [256]
weights. positions is integer [T] or [3,T]. table is BF16 [positions,64].
sections gives the three interleaved half-widths summing to 32. inv contains
256*K reciprocal V scales. slots is a contiguous integer vector of length T.
cache contains the four packet views (K, K scale, V, V scale).
Returns E4M3 Q [T,H,256], scale bytes [T,H,4,2] and BF16 gate [T,256*H].
The output kernel writes only the first T rows of a contiguous BF16 TND buffer.

## Constraints

Use only for cache-owning, eager TND prefill with T >= 1024, 512-token pages,
head dimension 256, rotary width 64, and (H,K) in (4,1), (8,1), (8,2), (16,1).
The caller must supply valid positions, finite inputs and unique live slots.
Negative slots skip writes. Unsupported preparation layouts return None before
mutation. The caller owns KV transfer synchronization and QFA layout selection.
Token count, page count, position stride and table length are runtime values.
Head counts, packet pitch, sections and epsilon specialize the kernel.

## Origin and Differences

Derived from the packed path in #27214 and the 16:1 extension in #27521.
Rotary lookup and slot continuity checks run inside the same launch as quantization.
This trades per-layer work for removal of two per-step auxiliary launches.

## Test Cases

See `test_packed_qfa_prefill.py` for byte comparisons against split QKV, native
MX quantization and cache scatter, tails, fragmented slots and output padding.

## Example

```python
prepared = prepare_qwen_qfa(x, qw, kw, positions, table, inv, slots, cache,
                            hq=16, hk=1, eps=1e-6, sections=[11, 11, 10])
if prepared is not None:
    q, scales, gate = prepared
    attention = run_tnd_qfa(q, scales, cache)
    finish_qwen_qfa(attention, gate, out)
```
