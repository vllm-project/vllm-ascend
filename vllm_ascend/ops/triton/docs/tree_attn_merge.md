# Split-KV Tree Attention Local Merge (`fused_tree_attn_merge`)

## Description

- **Function**: Fuses intra-tree local attention (`Q x K_new^T` with arbitrary DFS ancestor mask) and exact online-softmax LSE merging with prefix attention output `(out_prefix, lse_prefix)` from `npu_fused_infer_attention_score(..., sparse_mode=0, atten_mask=None, softmax_lse_flag=True)` in a **single BF16 Cube GQA-grouped Triton kernel launch per attention layer**.
- **Formula**: For query token `i` in request `b` (`bos = qsl[b]`, `qlen = qsl[b+1] - bos`), head `h` (KV head `hkv = h // G`):
  ```text
  S[i, j] = (q[bos+i, h] · k_new[bos+j, hkv]) * scale   if tree_mask[bos+i, j] == 1 else -inf
  m_loc   = max_j S[i, j]
  p_loc   = exp(S[i, j] - m_loc)
  l_loc   = sum_j p_loc
  lse_loc = m_loc + log(l_loc)
  o_loc   = (p_loc @ v_new[bos:eos, hkv]) / l_loc

  m       = max(lse_prefix, lse_loc)
  w_p     = exp(lse_prefix - m),   w_l = exp(lse_loc - m)
  out     = (out_prefix * w_p + o_loc * w_l) / (w_p + w_l)
  ```
- **Algorithm flow** (grid `(B, HKV)`):
  1. Each program handles one `(request b, kv_head hkv)` and loops over all `G = H // HKV` query heads sharing `hkv` (e.g., `G = 6` on Qwen3.8-27B: `H = 24, HKV = 4, D = 256`), eliminating `repeat_interleave` and loading `K_new, V_new`, and `tree_mask` once per KV head.
  2. Computes `[T_MAX, T_MAX]` local scores and `[T_MAX, D]` local outputs using Cube `tl.dot` with FP32 accumulation, merges with `(out_prefix, lse_prefix)` in FP32, and stores `out[bos:eos]`.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR & 950DT (A5) Products; Eager and `FULL_DECODE_ONLY` ACL graph capture/replay (`graph_diff = 0.0`).

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q` | Input | Packed query states `[T, H, D]` | `bfloat16`/`float16` | ND |
| `k_new`, `v_new` | Input | Speculative draft K/V states `[T, HKV, D]` (not yet in paged KV) | `bfloat16`/`float16` | ND |
| `out_prefix` | Input | Prefix FIA output `[T, H, D]` | `bfloat16`/`float16` | ND |
| `lse_prefix` | Input | Prefix FIA log-sum-exp `[T, H]` or `[T, H, 1]` | `float32` | ND |
| `tree_mask` | Input | Ancestor mask `[T, T_MAX]` (`1` iff ancestor or self) | `bool`/`int8`/`uint8` | ND |
| `query_start_loc` | Input | Cumulative request offsets `[B + 1]` | `int32` | ND |
| `scale` | Attribute | Attention scaling factor `D ** -0.5` | `float` | Scalar |
| `out` | Output | Merged attention output `[T, H, D]` | Same as `q` | ND |

## Constraints

- `qlen <= T_MAX (16)` per request; `H % HKV == 0`; `D` power of two (`D = 256` on Qwen3.8-27B).
- Prefix length `>= 1` (guaranteed during decode/spec-decode; prefix FIA returns finite `lse_prefix`).
- `split_kv_tree_attn_fused` imports `torch_npu` lazily so CPU unit tests can import `tree_attn_merge` without Ascend drivers.

## Origin and Differences

- **Origin**: Developed for Ascend NPUs to bypass `aclnnFusedInferAttentionScoreV5` error `561002` on custom `sparse_mode=0` masks with TND paged KV caches.
- **Differences**:
    - Eliminates paged KV-cache compaction completely: rejected draft branches are never written to paged KV cache.
    - Fuses local tree attention + online-softmax LSE merge into 1 Cube-accelerated Triton launch per layer.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_attn_npu.py
```

- Uses Qwen3.8-27B full-attention shapes (`H=24, HKV=4, D=256, block_size=128`) on ragged mixed chain + tree batches, verifying exactness against FP32 SDPA and `NPUGraph` capture/replay parity (`graph_diff == 0.0`).
