# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Packed input projections for DeepSeek V4.1 Flash on Ascend 950."""

import torch

QKV_INPUT_WIDTH = 5120
Q_A_WIDTH = 1280
SWA_KV_WIDTH = 512
MX_GROUP_SIZE = 32


def load_deepgemm():
    from vllm_ascend.third_party.deepgemm import load_deepgemm_for_flashmla

    return load_deepgemm_for_flashmla()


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
            or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu, torch.float32)
            or scale.shape != (width // MX_GROUP_SIZE, QKV_INPUT_WIDTH // MX_GROUP_SIZE)
        ):
            raise ValueError("DeepSeek V4.1 combined Q-A/KV requires unsharded bias-free FP8 checkpoint weights")
        matrices.append(weight.view(torch.uint8))
        scale = scale.detach()
        if scale.dtype == torch.float32:
            # The official checkpoint loader places E8M0 block scales in an FP32 parameter.
            scale = ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
        else:
            scale = scale.view(torch.uint8)
        scales.append(scale.repeat_interleave(MX_GROUP_SIZE, dim=0))
    packed_weight = torch.cat(matrices).view(torch.float8_e4m3fn)
    packed_scale = torch.cat(scales).view(torch.int16).T.contiguous().T
    return packed_weight, packed_scale


def prepare_flashmla_input_projections(layers):
    for layer in layers:
        if not hasattr(layer, "self_attn"):
            continue
        attn = layer.self_attn
        if attn.wq_a.weight.device.type != "npu" or attn.wq_a.weight.shape[-1] != QKV_INPUT_WIDTH:
            continue
        if (compressor := attn.compressor) is not None and compressor.ratio == 2:
            compressor.refresh_c2_projection_weight()
        projections = attn.dsa_attn.dsa_attn.impl
        qa, kv = projections.cv_wq_a, projections.cv_wkv
        qa_scheme, kv_scheme = qa._mxfp8_quant_method, kv._mxfp8_quant_method
        attn.flashmla_prefill_qkv = (
            not (qa._has_communication or kv._has_communication)
            and qa_scheme is not None
            and kv_scheme is not None
            and qa_scheme.group_size == kv_scheme.group_size == MX_GROUP_SIZE
            and qa_scheme.dynamic_mx_quant_scale_alg == kv_scheme.dynamic_mx_quant_scale_alg
        )
        q_b = projections.cv_wq_b
        scheme = q_b._mxfp8_quant_method
        if q_b._has_communication or scheme is None or scheme.group_size != MX_GROUP_SIZE:
            raise ValueError("Combined DeepSeek V4.1 Decode Q-A/KV requires an unsharded K32 MXFP8 Q-B")
        packed_weight, packed_scale = pack_qkv_weights(attn.wq_a, attn.wkv)
        if hasattr(attn, "packed_qkv_weight"):
            attn.packed_qkv_weight.copy_(packed_weight)
            attn.packed_qkv_scale.copy_(packed_scale)
        else:
            attn.register_buffer("packed_qkv_weight", packed_weight, persistent=False)
            attn.register_buffer("packed_qkv_scale", packed_scale, persistent=False)


def prepare_flashmla_draft_projections(layers):
    """Prepare one CANN MXFP8 Q-A/SWA-KV linear per native DSpark layer."""
    for layer in layers:
        attn = layer.self_attn
        if not attn.is_native_flashmla_draft or attn.wq_a.weight.device.type != "npu":
            continue
        projections = attn.dsa_attn.dsa_attn.impl
        qa, kv = projections.cv_wq_a, projections.cv_wkv
        qa_scheme, kv_scheme = qa._mxfp8_quant_method, kv._mxfp8_quant_method
        if (
            qa._has_communication
            or kv._has_communication
            or qa_scheme is None
            or kv_scheme is None
            or qa_scheme.group_size != MX_GROUP_SIZE
            or kv_scheme.group_size != MX_GROUP_SIZE
            or qa_scheme.dynamic_mx_quant_scale_alg != kv_scheme.dynamic_mx_quant_scale_alg
        ):
            continue
        try:
            weight, scale = pack_qkv_weights(attn.wq_a, attn.wkv)
        except ValueError:
            # Layouts outside the unsharded checkpoint contract retain the two linears.
            continue
        weight = weight.T.contiguous()
        scale = scale.T.contiguous().view(torch.uint8).reshape(-1, Q_A_WIDTH + SWA_KV_WIDTH, 2)
        if hasattr(attn, "packed_draft_qkv_weight"):
            attn.packed_draft_qkv_weight.copy_(weight)
            attn.packed_draft_qkv_scale.copy_(scale)
        else:
            attn.register_buffer("packed_draft_qkv_weight", weight, persistent=False)
            attn.register_buffer("packed_draft_qkv_scale", scale, persistent=False)


def project_flashmla_draft_qkv(attn, hidden_states):
    import torch_npu

    if not hidden_states.shape[0]:
        return hidden_states.new_empty((0, Q_A_WIDTH)), hidden_states.new_empty((0, SWA_KV_WIDTH))
    # Keep the original activation scale algorithm used by both separate MXFP8 linears.
    projection = attn.dsa_attn.dsa_attn.impl.cv_wq_a
    quantized, scale = projection.quantize(hidden_states.contiguous())
    combined = torch_npu.npu_quant_matmul(
        quantized,
        attn.packed_draft_qkv_weight,
        attn.packed_draft_qkv_scale,
        scale_dtype=torch.float8_e8m0fnu,
        pertoken_scale=scale,
        pertoken_scale_dtype=torch.float8_e8m0fnu,
        output_dtype=hidden_states.dtype,
        group_sizes=[1, 1, MX_GROUP_SIZE],
    )
    return combined.split((Q_A_WIDTH, SWA_KV_WIDTH), dim=-1)


def project_qkv(hidden_states, weight, weight_scale, *, prefill_quantize=None, packed_input=None):
    rows = hidden_states.shape[0]
    if packed_input is not None:
        quantized, scale = packed_input
        packed = (quantized[:rows], scale[:rows])
    elif prefill_quantize is None:
        from tile_kernels.quant import per_token_cast  # type: ignore[import-not-found]

        packed = per_token_cast(
            hidden_states,
            fmt="e4m3",
            num_per_channels=MX_GROUP_SIZE,
            round_sf=True,
            use_packed_ue8m0=True,
            use_tma_aligned_col_major_sf=True,
        )
    else:
        # Preserve Prefill's CANN scale selection and only repack its scale layout.
        quantized, scale = prefill_quantize(hidden_states)
        scale = scale.contiguous().view(torch.uint8).flatten(1).view(torch.int16).T.contiguous().T
        packed = (quantized, scale)
    combined = hidden_states.new_empty((rows, Q_A_WIDTH + SWA_KV_WIDTH))
    load_deepgemm().fp8_fp4_gemm_nt(packed, (weight, weight_scale), combined, recipe=(1, 1, MX_GROUP_SIZE))
    return combined.split((Q_A_WIDTH, SWA_KV_WIDTH), dim=-1)


def project_decode_qkv(impl, attn, hidden_states, swa_metadata, positions, *, packed_input=None):
    from tile_kernels.quant import norm_forward_and_per_token_cast  # type: ignore[import-not-found]

    from vllm_ascend.attention.dsa_v41 import dsv4_dsa_overlap_stream
    from vllm_ascend.utils import npu_stream_switch

    q_a, kv = project_qkv(hidden_states, attn.packed_qkv_weight, attn.packed_qkv_scale, packed_input=packed_input)
    aux_stream = dsv4_dsa_overlap_stream() if impl.multistream_dsv4_dsa_overlap else None
    if aux_stream is None:
        impl._write_decode_swa(attn, swa_metadata, kv, positions)
    else:
        main_stream = torch.npu.current_stream()
        aux_stream.wait_stream(main_stream)
        with npu_stream_switch(aux_stream):
            impl._write_decode_swa(attn, swa_metadata, kv, positions)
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
    if aux_stream is not None:
        torch.npu.current_stream().wait_stream(aux_stream)
    return q, (q_quant, q_scale) if fused_indexer else q_norm
