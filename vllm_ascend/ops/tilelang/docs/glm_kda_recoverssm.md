# GLM-5.3-Flash KDA decode

## Description

On Ascend 950, GLM-5.3-Flash with ReplaySSM can fuse four-tap causal convolution, SiLU, KDA verification and sigmoid-gated RMSNorm for one to seven draft tokens. Verify reads the FP32 checkpoint once per request and head. It records the corrections, per-token decay and normalized keys needed to recover any accepted prefix. Sampling runs before Commit updates the checkpoint.

For each step, the recurrence first scales each checkpoint column by its decay. With normalized key K, scaled query Q and sigmoid update weight b, the correction is b times the difference between V and the decayed state projected onto K. The state gains the outer product of the correction and K. Its projection onto Q gives the attention result. The fused path rounds the attention result to BF16 before applying gated RMSNorm, preserving the split path's intermediate precision.

## Parameters

| Parameter | Type | Layout |
| --- | --- | --- |
| Packed QKV, convolution weights | BF16 | [T, 3HD], [4, 3HD] |
| Convolution history | BF16 | [pages, W+2, 3HD], runtime page stride |
| Input gates, beta, output gate | BF16 | [1, T, H, D], [1, T, H], [T, H, D] |
| Checkpoint | FP32 | [pages, H, D, D], contiguous within each page |
| Corrections, decay and normalized keys | FP32 | [capacity, H, W, D] |
| Key records | BF16 | [capacity, H, W, 2D], first D columns written |
| Token offsets and page indices | int32 | [B+1], [B] |
| Output | BF16 | [1, T, H, D] |

## Constraints

D is 128. B is the request count, H the local head count and T the number of scheduled tokens. The record width W is the configured draft count plus one (2 to 8). Verify and Commit specialize on W at cache binding. Each request has a live length L from 0 to W. A one-row step in a speculative batch keeps its configured window. Ordinary decode without speculation uses the recurrent path.

A four-tap convolution reads three rows of history and stores the last L+2 unactivated rows for each nonempty request. For an accepted prefix of length A, Commit reads only the first A records and selects three history rows starting at offset A−1. Requests with zero accepted tokens skip recovery. Empty requests and null pages leave history untouched.

Regular tensor parallel execution keeps normalization in the captured segment across piecewise graph breaks. Full decode graphs can fuse it. The core returns raw attention when the caller still needs to normalize, or `None` after writing normalized output to the caller's buffer. PCP keeps the row mapping for the output projection unless indexed RMSNorm already applied it. Mixed batches retain separate convolution, Verify and normalization. Unsupported layouts and missing capture keys fall back before writes. Prefill, ordinary decode and Kimi keep their existing implementations.

## Origin and Differences

The GLM implementation uses TileLang DSL for both independent and fused Verify. Each Cube core projects checkpoints onto W key rows and W query rows in one 16-row tile. Unused rows are zeroed. Paired Vector cores receive the projection directly in UB and solve the causal updates. The two paths share the same FP32 reduction and correction order. The worker registers the split and fused Verify keys and the matching Commit layout before graph capture. Batch size, token strides, live lengths and accepted lengths are dynamic. Commit stages three checkpoints and two sets of records in 192 + 3W KiB of UB. Registration and device ownership follow the [TileLang warmup guide](../README.md).

The [GLM layer](../../../models/glm5next/kda.py) binds records, gate parameters and weights per layer. Registration uses the checkpoint layout, and each call receives the current checkpoint and convolution history. Only bias-free sigmoid gating enables fused normalization. Weight refits refresh the binding. KV initialization invalidates the builder's cached context so the next step binds the current page addresses, records and Commit kernel.

The [commit context](../../kda_recoverssm.py) compacts convolution history once. TileLang updates ordinary prefixes across layers. Triton handles boundary snapshots and the fallback. On Ascend 950 the boundary kernel skips remaining tiles of a request when its plan has no boundary update.

## Test Cases

CPU tests cover verification with three- and six-row windows, partial acceptance, boundary commits and capture misses before state updates.

    pytest -q tests/ut/ops/tilelang/test_glm_kda_recoverssm.py tests/ut/ops/test_kimi_kda_recoverssm.py tests/ut/models/test_glm5next_kda_dispatch.py

The single-card Ascend 950 test checks the fused output against a CPU recurrence, commits only the accepted prefix and uses that state in the next step. It also checks that other pages stay unchanged.

    pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_glm5next_kda_decode.py

## Example

With five draft tokens, the physical window has six rows. A request with
three live rows uses those rows for convolution and verification. If the
sampler accepts a prefix of two, Commit advances the checkpoint through
the second row. The next verification reads that checkpoint and its matching
convolution history. With two draft tokens, the same three live rows fill
a three-row record. Commit uses a stride of three rows per head even if
only one token is accepted.

[GLM dispatch tests](../../../../tests/ut/ops/tilelang/test_glm_kda_recoverssm.py)
check warmup reuse, changed views, and fallback before the first history write.
