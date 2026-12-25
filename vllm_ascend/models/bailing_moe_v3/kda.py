# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend KDA for Bailing V3's full-rank gates and separate convolution weights."""

import torch
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.models.bailing_moe_v3 import BailingMoeV3KimiDeltaAttention
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.kimi_kda import AscendKDARuntime, _normalize_causal_cache_indices
from vllm_ascend.ops.triton.kda.conv_state import copy_conv_state


@PluggableLayer.register_oot(name="BailingMoeV3KimiDeltaAttention")
class AscendBailingMoeV3KimiDeltaAttention(AscendKDARuntime, BailingMoeV3KimiDeltaAttention):
    """Ling projections and cache layout with the shared Ascend KDA runtime."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.num_spec = self.num_speculative_tokens
        self.gate_lower_bound = self.lower_bound if self.safe_gate else None
        self._conv_state_dim_first = is_conv_state_dim_first()
        self.register_buffer("ascend_conv1d_weight", None, persistent=False)

    @torch.no_grad()
    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        # This deferred hook runs after all three child weights are materialized.
        # The derived layout must not appear as an extra checkpoint parameter.
        convs = [layer.weight for layer in (self.q_conv1d, self.k_conv1d, self.v_conv1d)]
        expected = (self.projection_size_per_partition, 1, self.conv_size)
        if any(weight.shape != expected or weight.is_meta for weight in convs):
            raise ValueError(f"Ling KDA requires three materialized convolution weights with shape {expected}")
        packed = torch.cat(convs, dim=0).squeeze(1).t().to(act_dtype).contiguous()
        if self.ascend_conv1d_weight is None:
            self.ascend_conv1d_weight = packed
        else:
            self.ascend_conv1d_weight.copy_(packed)

    def _run_causal_conv1d(
        self,
        mixed_qkv: torch.Tensor,
        conv_weights_t: torch.Tensor,
        conv_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        cache_indices: torch.Tensor,
        initial_state_mode: torch.Tensor | None,
        *,
        run_mode: int,
        max_query_len: int = -1,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._conv_state_dim_first:
            conv_state = conv_state.transpose(-1, -2)
        requests = cache_indices.shape[0]
        if not requests:
            return torch.zeros_like(mixed_qkv)
        # AscendC expects activation-dtype, channel-contiguous convolution
        # states. Stage only live rows when the Mamba cache uses FP32 or DS.
        stage = conv_state.dtype != mixed_qkv.dtype or conv_state.stride(-1) != 1
        if stage:
            cache_indices = _normalize_causal_cache_indices(cache_indices)
            cache_indices = torch.where(cache_indices == NULL_BLOCK_ID, PAD_SLOT_ID, cache_indices)
            kernel_state = mixed_qkv.new_empty((requests + 1, *conv_state.shape[1:]))
            kernel_indices = torch.empty_like(cache_indices, dtype=torch.int32)
            copy_conv_state(conv_state, kernel_state, cache_indices, query_start_loc, kernel_indices, write_back=False)
        else:
            kernel_state, kernel_indices = conv_state, cache_indices
        result = super()._run_causal_conv1d(
            mixed_qkv,
            conv_weights_t,
            kernel_state,
            query_start_loc,
            kernel_indices,
            initial_state_mode,
            run_mode=run_mode,
            max_query_len=max_query_len,
            num_accepted_tokens=num_accepted_tokens,
            # Staged row zero is valid, so reserve the trailing row for padding.
            null_block_id=requests if stage else NULL_BLOCK_ID,
        )
        if stage:
            copy_conv_state(conv_state, kernel_state, cache_indices, query_start_loc, kernel_indices, write_back=True)
        return result

    @staticmethod
    def _run_chunk_kda(
        q, k, v, raw_gate, beta, initial_state, cu_seqlens, chunk_indices, a_log, dt_bias, *, lower_bound
    ):
        if lower_bound is None or get_ascend_device_type() != AscendDeviceType.A3:
            return AscendKDARuntime._run_chunk_kda(
                q,
                k,
                v,
                raw_gate,
                beta,
                initial_state,
                cu_seqlens,
                chunk_indices,
                a_log,
                dt_bias,
                lower_bound=lower_bound,
            )

        if (
            -5.0 <= lower_bound <= 0.0
            and q.shape[0] == 1
            and q.shape[-2:] == (8, 128)
            and q.shape[1] > 0
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and isinstance(cu_seqlens, (tuple, list))
            and len(cu_seqlens) == 2
            and cu_seqlens[0] == 0
            and cu_seqlens[1] == q.shape[1]
            and initial_state is not None
            and initial_state.dtype == torch.float32
            and beta.dtype == torch.float32
        ):
            from vllm_ascend.models.bailing_moe_v3.flash_kda_prefill import run_flash_kda_prefill

            result = run_flash_kda_prefill(q, k, v, raw_gate, beta, initial_state, a_log, dt_bias, lower_bound)
            if result is not None:
                return result

        # On A3 the native bounded-gate chunk kernel can change earlier rows
        # when a later gate changes. Use the causal Triton path for Ling prefill.
        from vllm_ascend.ops.triton.kda.kda import chunk_kda_with_fused_gate

        offsets = None
        if len(cu_seqlens) != 2 or cu_seqlens[-1] != q.shape[1]:
            offsets = torch.tensor(cu_seqlens, device=q.device, dtype=torch.int64)
        return chunk_kda_with_fused_gate(
            q,
            k,
            v.clone(),  # The Triton output uses V as scratch space.
            raw_gate,
            beta,
            a_log.reshape(-1),
            dt_bias,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=offsets,
            safe_gate=True,
            lower_bound=lower_bound,
        )

    def _run_recurrent(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        recurrent_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        state_indices: torch.Tensor,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if num_accepted_tokens is not None and q.shape[1] < state_indices.numel():
            # AscendC skips state updates when the previous accepted count
            # exceeds this query's length. Rebase only those rows after the
            # convolution has consumed the original offset. Full K+1 batches
            # bypass this branch without a host read of the accepted counts.
            lengths = cu_seqlens.diff()
            rebase = (lengths > 0) & (num_accepted_tokens > lengths)
            # A q=1 graph still sees all K+1 state columns. Keep the gather
            # in bounds even on an unused row, where the accepted count is
            # irrelevant but the graph executes the gather unconditionally.
            column = (num_accepted_tokens - 1).clamp(0, state_indices.shape[1] - 1).long()
            src = state_indices.gather(1, column[:, None]).flatten()
            dst = state_indices[:, 0]
            rebase &= (src > NULL_BLOCK_ID) & (src < recurrent_state.shape[0])
            rebase &= (dst > NULL_BLOCK_ID) & (dst < recurrent_state.shape[0])
            plan = self._ascend_kda_state_copy
            packed = plan.gather(recurrent_state, src.masked_fill(~rebase, PAD_SLOT_ID), None)
            plan.scatter(recurrent_state, packed, dst.masked_fill(~rebase, PAD_SLOT_ID))
            num_accepted_tokens = num_accepted_tokens.masked_fill(rebase, 1)
        return super()._run_recurrent(
            q,
            k,
            v,
            raw_gate,
            beta,
            recurrent_state,
            cu_seqlens,
            state_indices,
            num_accepted_tokens=num_accepted_tokens,
        )

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor, output: torch.Tensor) -> None:
        del positions
        if self.ascend_conv1d_weight is None:
            raise RuntimeError("Ling KDA convolution weights have not been packed")
        q, k, v, beta = self._project_qkv_beta(hidden_states)

        # This custom op is registered as a splitting op by the base layer.
        # Tracing _forward directly would specialize on the profile run's
        # empty attention metadata and compile a permanently zero KDA output.
        tokens = hidden_states.shape[0]
        shape = (tokens, self.local_num_heads, self.head_dim)
        gate = self.f_proj(hidden_states)[0].view(1, *shape)
        output_gate = self.g_proj(hidden_states)[0].view(*shape)
        core = hidden_states.new_empty((1, *shape))
        torch.ops.vllm.bailing_v3_kda_attention(q, k, v, gate, beta, core, self.prefix)
        self.o_norm.forward_oot(core, output_gate, out=core)
        output.copy_(self.o_proj(core.view(tokens, self.projection_size_per_partition))[0])

    def _forward(
        self,
        q_proj_states: torch.Tensor,
        k_proj_states: torch.Tensor,
        v_proj_states: torch.Tensor,
        g1: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        # The core op passes these arguments by name. AscendC consumes the
        # raw gate and applies A_log/dt_bias in-kernel; beta is already FP32.
        super()._forward(
            torch.cat((q_proj_states, k_proj_states, v_proj_states), dim=-1),
            g1,
            None,
            beta,
            core_attn_out,
            beta_is_preprocessed=True,
        )
