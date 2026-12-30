# KDA RecoverSSM Chunked Verify

## Description

Chunked Verify computes the speculative KDA outputs and the records used to
commit accepted tokens for GLM-5.3-Flash. The production entry point is
[`kda_recoverssm_verify`](../kda/recoverssm.py). On eligible batches it calls
[`launch_kda_chunked_verify`](../kda/chunked_verify.py).

Let $G_t$ be the elementwise product of the decays through token $t$. The
operator processes each request and head independently.

1. Prepare normalizes Q and K, forms the triangular coefficients, and stores
   each of $G_t k_t$ and $G_t q_t$ as a pair of BF16 values.
2. Project multiplies both parts by the BF16 checkpoint on Cube with FP32
   accumulation.
3. Solve adds the two parts and solves the triangular recurrence in FP32. It
   writes the Verify output and the records for post-sampling Commit.

Verify reads the checkpoint. The existing Commit path writes only the accepted
prefix. Atlas A3 supports Chunked Verify in eager execution and ACL Graph
replay.

## Parameters

The table describes the internal launch wrapper. $B$ is the batch size, $H$ the
local head count, $W$ the configured window, $D=128$ the head dimension, $T$ the
number of input tokens across the batch, and $R$ the record capacity ($R \ge B$).

| Parameter | Role | Dtype and layout |
| --- | --- | --- |
| `q`, `k`, `v` | Token inputs | BF16, `[1, T, H, D]` |
| `gate`, `beta` | Raw gates and beta | BF16 in GLM, `[1, T, H, D]` and `[1, T, H]` |
| `a_log`, `bias`, `lower_bound` | GLM gate parameters | FP32 in `[H]` and `[H × D]`, and a scalar in `[-5, 0)` |
| `checkpoint` | Read-only recurrent state | BF16, `[pages, H, D, D]` |
| `offsets`, `pages` | Token offsets and state page indices | Integer vectors of length `B + 1` and `B` |
| `out`, `correction` | Verify output and Commit correction | BF16 `[1, T, H, D]` and FP32 `[R, H, W, D]` |
| `records` | Raw keys written into the shared key/gate buffer. Raw gate slots are preserved | BF16, `[R, H, W, 2 × D]` |
| `decay_cache`, `normalized_key_cache` | Commit inputs written by Verify | Contiguous BF16 or FP32 with matching dtype, `[R, H, W, D]` |
| `workspace` | Shared worker scratch | BF16 probes and FP32 projections, coefficients, and rates |
| `batch`, `window` | Launch dimensions | Integer scalars $B$ and $W$ |

## Constraints

- GLM-5.3-Flash workers with `--use-replayssm` select this path automatically on
  Atlas A3 with PCP=1, BF16 KDA state, and MTP2–5 (a window of three to six
  tokens). The batch needs at least 128 request-head pairs, with 8, 16, 32, or 64
  local heads, and must fit the allocated workspace. Other cases use recurrent
  Verify.
- GLM-5.3-Flash uses FP32 decay and normalized-key records for both
  Chunked and Recurrent Verify to preserve precision during Commit.
- A qualifying worker allocates one workspace before graph capture and shares it
  across KDA layers. It reserves 25,120 bytes per configured request slot per
  local head. Workers whose `--max-num-seqs` and head count cannot reach the
  dispatch threshold skip allocation.
- The wrapper uses the supplied token, page, and record strides and follows
  the actual token offsets for short rows. Null-page rows write zero Verify
  outputs and preserve the corresponding records.

## Origin and differences

The recurrence follows the public GLM RecoverSSM prototype in
[vLLM #66551](https://github.com/vllm-project/vllm/pull/66551). The Ascend
implementation separates Cube projection from the FP32 solve and writes the
decay and normalized-key records for the existing cached Commit path.

## Test cases

The single-card tests compare Verify output, correction, and accepted-prefix
Commit against an independent CPU FP64 recurrence and check recurrent fallback
at the dispatch and workspace boundaries.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kda_recoverssm_chunked_verify_npu.py
```

## Example

Launch GLM-5.3-Flash on Atlas A3 with `--use-replayssm` and configure MTP with
two to five speculative tokens. Eligible decode batches use Chunked Verify
through the normal RecoverSSM entry point.
