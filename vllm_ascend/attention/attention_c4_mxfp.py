# SPDX-License-Identifier: Apache-2.0
"""Experimental Ascend 950 FlashInfer GQA, using the C8 metadata builder and PA_NZ utilities."""

from dataclasses import replace

import torch
import torch_npu

from vllm_ascend.attention.attention_c8_mxfp import (
    AscendC8MXFPAttentionBackend,
    AscendC8MXFPAttentionBackendImpl,
    mxfp_k_scale_cache_shape,
    mxfp_v_scale_cache_shape,
    scatter_mxfp_k_scale_cache,
    scatter_mxfp_pa_nz_kv_cache,
)
from vllm_ascend.attention.mxfp4_windows import merge_windows, pack_static_v, rotate, window_plan
from vllm_ascend.attention.utils import notify_kv_cache_written, wait_for_kv_layer_from_connector
from vllm_ascend.utils import uses_mooncake_connector

PAGE = 128
STATIC_V = 14
DYNAMIC_V = 5


def _nd(x):
    """FlashInfer expects ND metadata and query tensors. Never copy the paged caches."""
    raw = x.view(torch.uint8).contiguous()
    if torch_npu.get_npu_format(raw) != 2:
        flat = torch.empty(raw.numel(), device=x.device, dtype=torch.uint8)
        flat.copy_(raw.reshape(-1))
        raw = flat.view(raw.shape)
    return raw.view(x.dtype)


class AscendC4Backend(AscendC8MXFPAttentionBackend):
    is_c4_gqa = True
    windows = False

    @staticmethod
    def get_impl_cls():
        AscendC8MXFPAttentionBackend.get_impl_cls()
        return AscendC4Impl

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [PAGE]

    @classmethod
    def customize_spec(cls, spec):
        if (spec.num_kv_heads, spec.head_size, spec.head_size_v, spec.tokens_per_state) != (2, 256, 256, 1):
            raise ValueError("C4 requires two KV heads, D=256 and one state per token")
        # Two half-byte payloads and two E8M0 scales per group of 32.
        size = 256 + 16 + (1024 if cls.windows else 0)
        return replace(spec, dtype=torch.uint8, state_content_bytes=size)

    @classmethod
    def get_runtime_shapes_and_dtypes(cls, spec, num_blocks, layout=None, kernel_block_size=None):
        block = kernel_block_size or spec.block_size
        if block != PAGE or spec.block_size % block:
            raise ValueError("C4 requires 128-token kernel pages")
        count = num_blocks * (spec.block_size // block)
        payload = (count, 2, 4, block, 32)
        shapes = (
            payload,
            mxfp_k_scale_cache_shape(count, block, 2, 256),
            payload,
            mxfp_v_scale_cache_shape(count, block, 2, 256),
        )
        dtypes = (torch.uint8,) * 4
        if cls.windows:
            shapes += ((count, 2, block, 256),) * 2
            dtypes += (torch.bfloat16,) * 2
        return shapes, dtypes


class AscendC4WindowBackend(AscendC4Backend):
    windows = True


class AscendC4Impl(AscendC8MXFPAttentionBackendImpl):
    """One QFA call for the causal middle, optionally merged with BF16 sink and tail."""

    def _store(self, layer, key, value, cache, meta):
        from vllm_ascend.ops.triton.mxfp4_gqa import write_dynamic_v, write_high

        slots = meta.slot_mapping[: len(key)]
        if self.windows:
            write_high(key, value, slots, cache)
        packed, scales = torch_npu.npu_dynamic_mx_quant(key, dst_type=torch_npu.float4_e2m1fn_x2, round_mode="round")
        v = pack_static_v(value, layer.v_cache_scale_float_reciprocal) if self.static_v else torch.zeros_like(packed)
        scatter_mxfp_pa_nz_kv_cache(packed, v, cache[0], cache[2], slots)
        if not self.static_v:
            write_dynamic_v(value, slots, cache[2], cache[3])
        scatter_mxfp_k_scale_cache(scales.view(torch.uint8), cache[1], self._qfa_k_scale_slot_index(meta, slots, PAGE))
        notify_kv_cache_written()

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None
    ):
        if output is None or output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("C4 requires an unquantized output buffer")
        if attn_metadata is None:
            return output.zero_()
        meta = attn_metadata
        n = meta.num_actual_tokens
        if n == 0:
            return output
        if not meta.causal or self.sliding_window is not None or query.dtype != torch.bfloat16:
            raise NotImplementedError("C4 supports causal BF16 GQA without sliding windows")
        if self.vllm_config.kv_transfer_config is not None and not uses_mooncake_connector(
            self.vllm_config.kv_transfer_config
        ):
            raise NotImplementedError("C4 disaggregation requires Mooncake to transfer every cache component")
        if len(kv_cache) != (6 if self.windows else 4):
            raise ValueError("Unexpected C4 cache component count")
        wait_for_kv_layer_from_connector(layer.layer_name)
        q = query[:n]
        if self.hadamard is not None:
            q = rotate(q, self.hadamard)
        if key is not None and value is not None and self.kv_sharing_target_layer_name is None:
            k = key[:n]
            self._store(layer, rotate(k, self.hadamard) if self.hadamard is not None else k, value[:n], kv_cache, meta)
        output[:n] = self._attention(layer, q, kv_cache, meta)
        return output

    def _attention(self, layer, q, cache, meta):
        from flashinfer import quant_flash_attn, quant_flash_attn_metadata

        n = len(q)
        cu, seq = self._qfa_step_lengths(meta, n)
        table = meta.block_tables[: len(seq)]
        step = self._qfa_step_cache(meta)
        plan = None
        if self.windows:
            plan_key = ("c4_windows", cache[4].stride(0), len(cache[4]))
            if plan_key not in step:
                step[plan_key] = window_plan(cu, seq, table, n, cache[4].stride(0), len(cache[4]))
            plan = step[plan_key]
            table, seq = plan[3:]
        packed, qs = torch_npu.npu_dynamic_mx_quant(q, dst_type=torch_npu.float4_e2m1fn_x2, round_mode="round")
        max_q = meta.max_query_len or n
        qs, layout = self._qfa_query_scale_for_layout(qs, max_q)
        mask_mode = 0 if max_q == 1 else 3
        mode = STATIC_V if self.static_v else DYNAMIC_V
        options = dict(
            quant_mode=mode,
            cu_seqlens_q=cu,
            seqused_kv=seq,
            max_seqlen_q=max_q,
            max_seqlen_kv=-1,
            mask_mode=mask_mode,
            layout_q="TND",
            layout_q_descale=layout,
            layout_kv="PA_NZ",
            layout_out="TND",
        )
        schedule = ("c4", mode, self.windows, max_q, layout)
        if schedule not in step:
            step[schedule] = quant_flash_attn_metadata(self.num_heads, self.num_kv_heads, self.head_size, **options)
        vs = cache[3]
        if self.static_v:
            vs = _nd(layer.v_cache_scale.reshape(2, 256, 1).expand(-1, -1, 2))
        fp4 = torch.float4_e2m1fn_x2
        e8 = torch.float8_e8m0fnu
        middle, lse = quant_flash_attn(
            _nd(packed).view(fp4),
            cache[0].view(fp4),
            cache[2].view(fp4),
            _nd(qs).view(e8),
            cache[1].view(e8),
            vs.view(e8),
            block_table=_nd(table),
            metadata=step[schedule],
            attn_mask=_nd(self._qfa_int8_mask(meta)) if mask_mode else None,
            softmax_scale=self.scale,
            quant_schema=2,
            return_softmax_lse=self.windows,
            **options,
        )
        if plan is not None:
            return merge_windows(q, cache, middle, lse, plan)
        return middle
