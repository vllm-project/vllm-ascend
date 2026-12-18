# packed_gdn_prepare

## Description

Prepare local projections for Qwen3.5 MoE gated delta attention. One Triton launch copies QKV, B and A and clears all output rows. The gate Z aliases the original projection. Gated RMSNorm subsequently writes only live rows into the cleared buffer.

## Parameters

For T tokens, QKV width W, H local value heads and head dimension D, the inputs are QKVZ `[T, W + H * D]` and BA `[T, 2 * H]`. The optional output buffer has shape [T, H, D]. The result contains QKV [T, W], Z [T, H, D], B and A [T, H] each, and the cleared output.

## Constraints

Use flat Q, K, V, Z and B, A ordering on the same NPU with unit feature strides. Row padding is allowed. The output must be contiguous, match the QKVZ dtype and device, and use separate storage. An empty batch skips the launch.

## Origin and Differences

Adapted from the packed preparation in [#25103](https://github.com/vllm-project/vllm-ascend/pull/25103). Unlike the functional fused GDN preparation wrapper, this path can initialize caller-owned storage inside the attention custom op. It distributes eight-token tiles across blocks of 1024 features. Token count and total tasks are runtime arguments.

## Test Cases

Run the packed case in tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare.py for 0, 1, 8, 33 and 4096 tokens. It checks padded strides, zero initialization, storage reuse and equality with contiguous-gate normalization.

## Example

    from vllm_ascend.ops.triton.fla.packed_gdn_prepare import packed_gdn_prepare

    # qkvz [4096, 10240], ba [4096, 64], out [4096, 32, 128]
    qkv, z, b, a, core = packed_gdn_prepare(qkvz, ba, 6144, 32, 128, core_attn_out=out)
