# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Packed input projections for DeepSeek V4.1 Flash on Ascend 950."""

from functools import cache

import torch
import torch.nn.functional as F

C2_PROJECTION_ROWS = (128, 256, 512, 1024)
QKV_INPUT_WIDTH = 5120
Q_A_WIDTH = 1280
SWA_KV_WIDTH = 512
MX_GROUP_SIZE = 32


def load_deepgemm():
    from vllm_ascend.third_party.deepgemm import load_deepgemm as load_bundled

    return load_bundled()


@cache
def warmup_c2_projection(device, max_tokens):
    """Compile the verified projection shapes before graph capture."""
    rows_to_compile = tuple(rows for rows in C2_PROJECTION_ROWS if rows <= max_tokens)
    if not rows_to_compile:
        return rows_to_compile

    dg = load_deepgemm()
    with torch.npu.device(device), torch.device("meta"):
        previous = dg._C.get_dry_run()
        dg._C.set_dry_run(True)
        try:
            weight = torch.empty((2 * SWA_KV_WIDTH, QKV_INPUT_WIDTH), dtype=torch.bfloat16)
            for rows in rows_to_compile:
                source = torch.empty((rows, QKV_INPUT_WIDTH), dtype=torch.bfloat16)
                output = torch.empty((rows, 2 * SWA_KV_WIDTH), dtype=torch.float32)
                dg.bf16_gemm_nt(source, weight, output)
        finally:
            dg._C.set_dry_run(previous)
    return rows_to_compile


@torch.library.custom_op("vllm_ascend::dsv41_c2_project", mutates_args=())
def c2_project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
    if x.shape[0]:
        load_deepgemm().bf16_gemm_nt(x, weight, out)
    return out


@c2_project.register_fake
def _fake_c2_project(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


def pack_qkv_weights(qa, kv):
    """Preserve the K32 E8M0 bytes from the framework's loaded weights."""
    matrices, scales = [], []
    for projection, width in ((qa, Q_A_WIDTH), (kv, SWA_KV_WIDTH)):
        weight = projection.weight.detach()
        scale = getattr(projection, "weight_scale", None)
        if (
            weight.dtype != torch.float8_e4m3fn
            or weight.shape != (width, QKV_INPUT_WIDTH)
            or getattr(projection, "bias", None) is not None
            or scale is None
            or scale.element_size() != 1
            or scale.shape != (width // MX_GROUP_SIZE, QKV_INPUT_WIDTH // MX_GROUP_SIZE)
        ):
            raise ValueError("DeepSeek V4.1 combined Q-A/KV requires unsharded bias-free FP8 checkpoint weights")
        matrices.append(weight.view(torch.uint8))
        scales.append(scale.detach().view(torch.uint8).repeat_interleave(MX_GROUP_SIZE, dim=0))
    packed_weight = torch.cat(matrices).view(torch.float8_e4m3fn)
    packed_scale = torch.cat(scales).view(torch.int16).T.contiguous().T
    return packed_weight, packed_scale


def prepare_target_qkv(layers):
    from vllm.config import get_current_vllm_config

    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.models.deepseek_v41.cache_config import uses_a5_packed_cache

    parallel = get_current_vllm_config().parallel_config
    if (
        not uses_a5_packed_cache()
        or parallel.tensor_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not get_ascend_config().multistream_dsv4_dsa_overlap
    ):
        raise ValueError("Combined DeepSeek V4.1 Q-A/KV requires Ascend 950, TP=PCP=DCP=1 and DSA overlap")

    for layer in layers:
        if not hasattr(layer, "self_attn"):
            continue
        attn = layer.self_attn
        q_b = attn.dsa_attn.dsa_attn.impl.cv_wq_b
        scheme = q_b._mxfp8_quant_method
        if q_b._has_communication or scheme is None or scheme.group_size != MX_GROUP_SIZE:
            raise ValueError("Combined DeepSeek V4.1 Q-A/KV requires an unsharded K32 MXFP8 Q-B")
        packed_weight, packed_scale = pack_qkv_weights(attn.wq_a, attn.wkv)
        if hasattr(attn, "decode_qkv_weight"):
            attn.decode_qkv_weight.copy_(packed_weight)
            attn.decode_qkv_scale.copy_(packed_scale)
        else:
            attn.register_buffer("decode_qkv_weight", packed_weight, persistent=False)
            attn.register_buffer("decode_qkv_scale", packed_scale, persistent=False)


def project_decode_qkv(impl, attn, hidden_states, cos, sin, swa_metadata):
    from tile_kernels.quant import norm_forward, norm_forward_and_per_token_cast, per_token_cast

    # The kernel consumes an M-aligned packed input. Truncate back to live rows
    # before metadata-based writes and before the Q-B projection.
    rows = hidden_states.shape[0]
    source = F.pad(hidden_states, (0, 0, 0, -rows % MX_GROUP_SIZE)) if rows % MX_GROUP_SIZE else hidden_states
    packed = per_token_cast(
        source,
        fmt="e4m3",
        num_per_channels=MX_GROUP_SIZE,
        round_sf=True,
        use_packed_ue8m0=True,
        use_tma_aligned_col_major_sf=True,
    )
    combined = source.new_empty((source.shape[0], Q_A_WIDTH + SWA_KV_WIDTH))
    load_deepgemm().fp8_fp4_gemm_nt(
        packed, (attn.decode_qkv_weight, attn.decode_qkv_scale), combined, recipe=(1, 1, MX_GROUP_SIZE)
    )
    q_a, kv = combined[:rows].split((Q_A_WIDTH, SWA_KV_WIDTH), dim=-1)
    fused_indexer = impl.role.is_index_source and attn.indexer.fused_prologue_qw is not None
    (q_quant, q_scale), q_norm, _, _ = norm_forward_and_per_token_cast(
        q_a,
        attn.q_norm.weight,
        attn.q_norm.variance_epsilon,
        fmt="e4m3",
        num_per_channels=MX_GROUP_SIZE,
        round_sf=True,
        use_packed_ue8m0=True,
        with_out_bf16=impl.role.is_index_source and not fused_indexer,
    )
    q_scale = q_scale.view(torch.uint8).unflatten(-1, (-1, 2))
    q_b = attn.dsa_attn.dsa_attn.impl.cv_wq_b
    q = q_b.matmul(q_quant, q_scale, bias=attn.wq_b.bias).unflatten(-1, (-1, attn.head_dim))
    kv = norm_forward(kv, attn.kv_norm.weight, attn.kv_norm.variance_epsilon)[0].view(-1, 1, attn.head_dim)
    impl._apply_rotary(attn, kv, cos, sin)
    impl._write_swa_cache(attn, swa_metadata, kv.squeeze(1))
    return q, (q_quant, q_scale) if fused_indexer else q_norm
