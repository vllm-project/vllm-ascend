# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM bounded-gate contracts for the AscendC KDA operators."""

import torch

from vllm_ascend.device.device_config import is_310p, is_950
from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states, scatter_states
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output

KDA_MAX_RECURRENT_TOKENS = 8
KDA_C32_HEAD_DIM = 128
KDA_C32_MAX_TOKENS = 131072


def _get_c32_prefill(q, lower_bound):
    """Select C32 for the supported tensor contract and a bounded-gate model."""
    # C32 仅接管 prefill；recurrent/decode 仍走下方原有 recurrent_kda。
    # 选路要求 q 为 BF16、BSND [1, T, H, 128]，H=4/8，T=1..131072；
    # 模型保证 Q/K/V 的 head 数相同且 K=V=128，完整输入契约由后端校验。
    # lower_bound 非 None 表示有界 gate，按模型实际值传入，合法域为 [-5, 0)，
    # 不固定为 -5，非法值由后端报错。
    # 此处不限制 cu 的段数、段长或比例：同一 B=1 可包含多个压缩后的序列，
    # 使用 builder 去空段后的严格递增 [0, ..., T]，keep_meta 同步过滤缓存索引。
    if (
        q.dtype != torch.bfloat16
        or q.shape[0] != 1
        or q.shape[2] not in (4, 8)
        or q.shape[3] != KDA_C32_HEAD_DIM
        or not 1 <= q.shape[1] <= KDA_C32_MAX_TOKENS
        or lower_bound is None
    ):
        return None
    if is_310p() or is_950():
        return None
    # C32 后端支持 A2/A3；排除 310P/A5，并在 worker 选卡后惰性加载实验包。
    # 需安装支持动态 lower/cu 和状态接口的新 wheel。未安装或无 C32 导出时
    # 返回 None，保留原 prefill；已安装包的依赖损坏或算子执行失败则直接报错。
    try:
        import fla_npu_experimental
    except ModuleNotFoundError as exc:
        if exc.name != "fla_npu_experimental":
            raise
        return None
    return getattr(fla_npu_experimental, "flash_kda_fwd_c32", None)


def recurrent_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    cu_seqlens,
    state_indices,
    a_log,
    dt_bias,
    lower_bound,
    num_accepted_tokens=None,
    output_buffer=None,
    *,
    use_upstream_recurrent=False,
):
    """Update the selected VK state slots, including MTP rejection rollback."""
    num_seqs = cu_seqlens.numel() - 1
    state_indices = state_indices[:num_seqs]
    if num_accepted_tokens is not None:
        num_accepted_tokens = num_accepted_tokens[:num_seqs]
    if use_upstream_recurrent:
        # The upstream GLM package imports FLA, which can initialize an NPU
        # context before the worker selects its device during model discovery.
        from vllm.models.glm5next.nvidia.ops.third_party.kda import fused_recurrent_kda

        output, _ = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=raw_gate,
            beta=raw_beta,
            initial_state=state,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted_tokens,
            a_log=a_log,
            g_bias=dt_bias,
            lower_bound=lower_bound,
            compute_gate=True,
            sigmoid_beta=True,
        )
    else:
        output = run_recurrent_kda(
            q,
            k,
            v,
            raw_gate,
            raw_beta,
            state,
            cu_seqlens,
            state_indices,
            a_log,
            dt_bias,
            lower_bound=lower_bound,
            beta_is_preprocessed=False,
            num_accepted_tokens=num_accepted_tokens,
        )
    if output_buffer is not None:
        write_recurrent_output(output, output_buffer, cu_seqlens)
        return output_buffer
    return output


def chunk_kda(
    q,
    k,
    v,
    raw_gate,
    raw_beta,
    state,
    state_indices,
    has_initial_state,
    metadata,
    a_log,
    dt_bias,
    lower_bound,
):
    """Run C32 prefill with the model's actual gate bound and compacted cu."""
    if metadata.keep_meta is not None:
        state_indices = state_indices[metadata.keep_meta]
        has_initial_state = has_initial_state[metadata.keep_meta]
    initial_state = gather_initial_states(state, state_indices, has_initial_state).float().contiguous()
    cu_seqlens = metadata.cu_seqlens_host if metadata.cu_seqlens_kern is None else metadata.cu_seqlens_kern
    c32_prefill = _get_c32_prefill(q, lower_bound)
    if c32_prefill is not None:
        # 已 gather 的 VK 初态送入 C32，导出的 VK 末态仍由下方原逻辑 scatter 回缓存。
        output, final_state, *_ = c32_prefill(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            raw_gate.float().contiguous(),
            raw_beta.float().contiguous(),
            q.shape[-1] ** -0.5,
            layout="BSND",
            initial_state=initial_state,
            output_final_state=True,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            # builder 的 chunk64 描述不能用于 C32，由 ACLNN 按实际 cu 推导固定 32 的映射。
            chunk_indices=None,
            A_log=a_log.reshape(-1).contiguous(),
            dt_bias=dt_bias.contiguous(),
            safe_gate=True,
            lower_bound=lower_bound,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
    else:
        output, final_state = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            raw_beta.float().sigmoid(),
            initial_state,
            cu_seqlens,
            metadata.chunk_indices_chunk64_host,
            a_log,
            dt_bias,
            lower_bound=lower_bound,
            use_qk_l2norm_in_kernel=True,
        )
    scatter_states(state, final_state.to(state.dtype), state_indices)
    return output
