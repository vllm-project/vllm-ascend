#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""A3/A2 QFA INT8-GQA attention (quant_mode=12).

``--kv-cache-dtype int8`` with the checkpoint's ``QK_INT8_DYNAMIC_V_INT8``
quant_type is the sole entry: the KV cache is packet-packed INT8 (PA_NZ
paged K/V, TND Q with NT q_descale, per-token K descale stored per page,
per-head static V descale). One QFA call per step covers decode and
prefill alike.
"""

from dataclasses import replace

import torch
import torch_npu
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionType  # type: ignore[import-not-found]
from vllm.v1.attention.ops.pcp import _gather_prefill_cache_inputs  # type: ignore[import-not-found]
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendMetadata,
)
from vllm_ascend.attention.context_parallel.common_cp import get_pcp_num_replicated_tokens
from vllm_ascend.attention.utils import (
    KVCacheRuntimeShapes,
    notify_kv_cache_written,
)
from vllm_ascend.compilation.updatable_graph import get_capture_resource
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    attention_transfer_window,
)
from vllm_ascend.ops.triton.qfa_kv_scatter import _is_pow2

QFA_INT8_GQA_QUANT_MODE = 12
QFA_INT8_SCALE_LEVEL = 127.0
QFA_MASK_NO_MASK = 0
QFA_MASK_CAUSAL = 3
QFA_INT8_NZ_DIM_FRAG = 32


def _validate_qfa_int8_packet(head_dim: int, block_size: int) -> None:
    if head_dim % QFA_INT8_NZ_DIM_FRAG:
        raise ValueError(f"QFA INT8 packet requires head_dim divisible by {QFA_INT8_NZ_DIM_FRAG}, got {head_dim}.")
    if block_size <= 0:
        raise ValueError("QFA INT8 packet requires a positive block size.")


def qfa_int8_page_size_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Each token and head stores INT8 K and V plus one FP32 K descale."""
    _validate_qfa_int8_packet(head_dim, block_size)
    return num_kv_heads * block_size * (2 * head_dim + 4)


def qfa_int8_cache_spec(spec: "AttentionSpec") -> "AttentionSpec":
    """Budget the K descale into the page so the planner sizes the pool.

    Mirrors mxfp_cache_spec: keep the real D and the scheduler block size,
    raise ``state_content_bytes`` so the packet's extra FP32 section is
    accounted for in page_size_bytes.

    The packet geometry is validated here, at planning time, so unsupported
    shapes fail at startup instead of at the first cache write: equal K/V
    head sizes, a multiple-of-32 head size (the packet layout), and
    power-of-two KV head and fragment counts (head_size // 32, from the
    scatter kernels' ``tl.arange`` ranges, not the attention operator).
    """
    head_size_v = getattr(spec, "head_size_v", None)
    if head_size_v is not None and head_size_v != spec.head_size:
        raise ValueError("QFA INT8 requires equal K and V head sizes.")
    num_frags = spec.head_size // QFA_INT8_NZ_DIM_FRAG
    if spec.head_size % QFA_INT8_NZ_DIM_FRAG or not (_is_pow2(spec.num_kv_heads) and _is_pow2(num_frags)):
        raise ValueError(
            "QFA INT8 requires a multiple-of-32 head size (the packet's 32-byte "
            "lanes) and power-of-two KV head and fragment counts (head_size // 32, "
            "from the scatter kernels' tl.arange ranges, not the attention operator): "
            f"got heads={spec.num_kv_heads}, head_size={spec.head_size}."
        )
    _validate_qfa_int8_packet(spec.head_size, spec.block_size)
    result = replace(spec, dtype=torch.int8, state_content_bytes=2 * spec.head_size + 4)
    page_size_padded = getattr(result, "page_size_padded", None)
    unpadded_bytes = getattr(result, "unpadded_page_size_bytes", None)
    if page_size_padded is not None and unpadded_bytes is not None and page_size_padded < unpadded_bytes:
        raise ValueError("QFA INT8 padded page is smaller than its K/V and descale payload.")
    return result


def qfa_int8_packet_shapes_and_dtypes(
    num_kernel_blocks: int, num_kv_heads: int, head_dim: int, block_size: int
) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
    """Describe PA_NZ components in physical packet order (K, K_descale, V)."""
    _validate_qfa_int8_packet(head_dim, block_size)
    nz_shape = (num_kernel_blocks, num_kv_heads, head_dim // QFA_INT8_NZ_DIM_FRAG, block_size, QFA_INT8_NZ_DIM_FRAG)
    # MooncakeConnectorV2 expects three dimensions per block for HND dispatch.
    descale_shape = (num_kernel_blocks, num_kv_heads, block_size, 1)
    return (nz_shape, descale_shape, nz_shape), (torch.int8, torch.float32, torch.int8)


class AscendQFAInt8AttentionBackend(AscendAttentionBackend):
    """Backend for A3 QFA INT8 KV cache layers (quant_mode=12 PA_NZ packet)."""

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if type(spec) is AttentionSpec and spec.dtype == torch.int8:
            return qfa_int8_cache_spec(spec)
        return spec

    @classmethod
    def get_runtime_shapes_and_dtypes(
        cls,
        spec: AttentionSpec,
        num_blocks: int,
        layout: KVCacheLayout = KVCacheLayout.LBNHC,
        kernel_block_size: int | None = None,
    ) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
        # PA_NZ fixes the axes of K, K_descale and V for both pool layouts.
        del layout
        block_size = spec.block_size if kernel_block_size is None else kernel_block_size
        if block_size <= 0 or spec.block_size % block_size:
            raise ValueError("Attention kernel block size must divide the manager block size.")
        if spec.head_size_v != spec.head_size:
            raise ValueError("QFA INT8 requires equal K and V head sizes.")
        if spec.dtype != torch.int8 or spec.state_content_bytes != 2 * spec.head_size + 4:
            raise ValueError("QFA INT8 runtime views require a packed INT8 cache spec.")
        runtime_blocks = num_blocks * (spec.block_size // block_size)
        return qfa_int8_packet_shapes_and_dtypes(runtime_blocks, spec.num_kv_heads, spec.head_size, block_size)

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type["AscendQFA3Int8Impl"]:
        return AscendQFA3Int8Impl


class AscendQFA3Int8Impl(AscendAttentionBackendImpl):
    """INT8 KV cache backend computed by the A3 QFA paged operator.

    Activated by ``--kv-cache-dtype int8`` plus the checkpoint's
    ``QK_INT8_DYNAMIC_V_INT8`` quant_type alone (no recipe gate, the mxfp8
    precedent). Structure mirrors the C8-MXFP backend with INT8 semantics:

    - Cache: one raw INT8 allocation per layer, packet-packed
      ``[K(PA_NZ) | K_descale(FP32, (Bn,N,Bs,1)) | V(PA_NZ)]``.
    - Write path (reshape_and_cache): Q/K per-token-head dynamic
      quantization (``npu_dynamic_quant``), V static per-head
      (layer.v_cache_scale, the fa_v.scale calibration channel), scattered
      into the packet views by the triton kernels in ``qfa_kv_scatter``.
    - Read path: one QFA call per step for the whole batch (decode and
      prefill alike).

    Precondition violations fail fast (unsupported model shapes must not
    silently detour to a different numerics path).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._validate_supported_config()
        logger.info_once(
            "A3 QFA INT8 KV cache attention enabled (--kv-cache-dtype "
            "int8 with the QK_INT8_DYNAMIC_V_INT8 quant_type); one QFA "
            "call per step for decode and prefill alike. KV written via "
            "the triton scatter kernels over the packet views."
        )
        # Build the constants eagerly so their host-to-device copies happen
        # during module setup instead of inside a graph capture window
        # (aclrtMemcpy is rejected in GLOBAL capture). The helpers below keep
        # the lazy device-change fallback.
        device = torch.device("npu", torch.npu.current_device())
        self._p_scale = torch.tensor([QFA_INT8_SCALE_LEVEL], dtype=torch.float32, device=device)
        self._ones_v_scale = torch.ones(self.num_kv_heads, dtype=torch.float32, device=device)

    def _validate_supported_config(self) -> None:
        """Reject unsupported combinations up front (review findings).

        Each check turns a combination the packed path cannot serve into an
        actionable startup error instead of a cryptic operator or numerics
        failure later in the serve path.
        """
        if self.vllm_config.cache_config.kv_cache_dtype_skip_layers:
            raise NotImplementedError(
                "A3 QFA INT8 does not support --kv-cache-dtype-skip-layers: cache "
                "planning, backend selection, and scale loading all follow the "
                "global scheme, so a skipped layer would still be rewritten as INT8."
            )
        if not get_current_hardware_profile().supports(HardwareCapability.QFA_INT8_PAGED_ATTENTION):
            raise NotImplementedError(
                "A3 QFA INT8 requires A2/A3 hardware: the quant_flash_attn INT8 "
                "paged operator (quant_mode=12) has no kernel for this device."
            )

    def _capture_safe_constants(self, device):
        """p_scale, built once per device."""
        if self._p_scale is None or self._p_scale.device != device:
            self._p_scale = torch.tensor([QFA_INT8_SCALE_LEVEL], dtype=torch.float32, device=device)
        return self._p_scale

    # ------------------------------------------------------------------
    # per-step derivations (graph-replay safe; shared across layers via
    # the step cache, c8_mxfp pattern)
    # ------------------------------------------------------------------
    def _step_cache(self, attn_metadata: AscendMetadata) -> dict:
        # Static Kernel collects operators in a temporary plain NPUGraph that
        # is never replayed. There is no active UpdatableGraph capture then,
        # so get_capture_resource() hands out a fresh dict and keeps tensors
        # produced by the dump out of both the shared step cache and the
        # replayable graph. During a real FULL graph capture it owns the dict
        # on the UpdatableGraph instead, preserving cross-layer reuse.
        if torch.npu.is_current_stream_capturing():
            return get_capture_resource(("qfa_int8_step_cache", id(attn_metadata)), dict)
        cache = getattr(attn_metadata, "qfa_int8_step_cache", None)
        if cache is None:
            cache = {}
            attn_metadata.qfa_int8_step_cache = cache
        return cache

    def _step_lengths(self, attn_metadata: AscendMetadata, num_tokens: int):
        """(cu_seqlens_q, seqused_kv) derived once per step on device.

        The clamp/cummax sanitizes the padded tail (stale -1 entries from
        larger earlier steps) the same way the C8-MXFP backend does.
        """
        cache = self._step_cache(attn_metadata)
        lengths = cache.get("lengths")
        if lengths is None:
            lengths = (
                attn_metadata.query_start_loc_gpu.clamp(min=0, max=num_tokens).cummax(dim=0).values.to(torch.int32),
                attn_metadata.seq_lens_gpu.clamp(min=1).to(torch.int32),
            )
            cache["lengths"] = lengths
        return lengths

    def _step_qfa_options(
        self,
        attn_metadata: AscendMetadata,
        cu_seqlens_q: torch.Tensor,
        seqused_kv: torch.Tensor,
        max_seqlen_q: int,
        mask_mode: int,
    ) -> dict:
        """Keyword options shared by the metadata op and the main call.

        One dict consumed by both quant_flash_attn_metadata and
        quant_flash_attn: the plan and the kernel see the same geometry by
        construction. layout_kv stays explicit because the flashinfer
        default is PA_BBND, not this cache's PA_NZ.
        """
        cache = self._step_cache(attn_metadata)
        options = cache.get("qfa_options")
        if options is None:
            options = dict(
                quant_mode=QFA_INT8_GQA_QUANT_MODE,
                layout_q="TND",
                layout_q_descale="NT",
                layout_kv="PA_NZ",
                layout_out="TND",
                mask_mode=mask_mode,
                cu_seqlens_q=cu_seqlens_q,
                seqused_kv=seqused_kv,
                max_seqlen_q=max_seqlen_q,
                # Contract: an int upper bound on the real max KV length; the
                # -1 default corrupts numerics and a per-step .item() is a
                # capture-rejected D2H sync -- pin the model-length constant.
                max_seqlen_kv=int(self.vllm_config.model_config.max_model_len),
            )
            cache["qfa_options"] = options
        return options

    def _step_paged_metadata(
        self,
        attn_metadata: AscendMetadata,
        options: dict,
    ) -> torch.Tensor:
        """Build V6 paged metadata using the same options as attention.

        Captured graphs derive the plan from the live lengths on replay.
        When the step cache is available, layers share the plan.
        """
        cache = self._step_cache(attn_metadata)
        meta = cache.get("paged_metadata")
        if meta is None:
            import flashinfer

            meta = flashinfer.quant_flash_attn_metadata(
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                **options,
            )
            cache["paged_metadata"] = meta
        return meta

    def _step_slot_index(self, attn_metadata: AscendMetadata, slot_mapping: torch.Tensor, block_size: int):
        """slot -> (page, pos) index tensors for the packet writes, once.

        ``block_size`` comes from the step's own cache view (the NZ shape's
        4th axis), not from the forward-bound references, so the helper has
        no dependence on which path ran first.
        """
        cache = self._step_cache(attn_metadata)
        slot_index = cache.get("slot_index")
        if slot_index is None:
            safe = slot_mapping.to(torch.long).clamp(min=0)
            slot_index = (safe // block_size, safe % block_size)
            cache["slot_index"] = slot_index
        return slot_index

    # ------------------------------------------------------------------
    # write path
    # ------------------------------------------------------------------
    def reshape_and_cache(  # type: ignore[override]
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize and scatter K/V (+ K descale) into the packet cache."""
        # The stock call site passes ``output`` as the 6th positional argument
        # (``self.reshape_and_cache(q, k, v, kv_cache, meta, output)``), so it
        # lands in ``*args`` here, not ``kwargs``.
        output = args[0] if args else kwargs.get("output")
        if key is None or value is None or (not attn_metadata.pcp_partitioned and attn_metadata.num_actual_tokens == 0):
            return query, key, value, output

        if len(kv_cache) != 3:
            raise RuntimeError(
                f"A3 QFA INT8 requires a (k, k_descale, v) packet cache tuple, got length {len(kv_cache)}."
            )
        k_nz, k_descale, v_nz = kv_cache

        if attn_metadata.pcp_partitioned:
            local_tokens = attn_metadata.pcp_local_num_input_tokens
            assert local_tokens is not None
            if key.shape[0] < local_tokens or value.shape[0] < local_tokens:
                raise RuntimeError(
                    "PCP GQA input is shorter than the rank-local padded batch: "
                    f"key={key.shape[0]}, value={value.shape[0]}, expected at least {local_tokens}."
                )
            (key, value), slot_mapping = _gather_prefill_cache_inputs(
                (key[:local_tokens], value[:local_tokens]),
                attn_metadata.slot_mapping,
                get_pcp_num_replicated_tokens(attn_metadata.num_decode_tokens, self.is_pcp_decode_sharded),
            )
        else:
            n = attn_metadata.num_actual_tokens
            key, value = key[:n], value[:n]
            slot_mapping = attn_metadata.slot_mapping[:n]

        # Per-token-head dynamic K quantization: payload + FP32 descale [T, N].
        k_int8, k_descale_tok = torch_npu.npu_dynamic_quant(key, dst_type=torch.int8)
        # V static per-head scale: the calibrated fa_v.scale channel
        # (layer.v_cache_scale, ones fallback for uncalibrated weights). The
        # fused npu_quantize replaces the manual round/clamp/cast chain
        # (probe-verified bit-exact on in-range values; out-of-range tokens
        # saturate to the int8 domain edge instead of the +/-127 clamp).
        # forward resolves the scale once and passes it here; a bare caller
        # without one falls back to the per-layer resolution.
        v_scale = kwargs.get("v_scale")
        if v_scale is None:
            v_scale = self._layer_v_scale(None)
        v_int8 = torch_npu.npu_quantize(value, v_scale, None, torch.int8, axis=1, div_mode=True)

        pages, pos = self._step_slot_index(attn_metadata, slot_mapping, k_nz.shape[3])

        # Padded rows arrive clamped to slot 0 (null block), keeping shapes
        # static for aclgraph capture.
        from vllm_ascend.ops.triton.qfa_kv_scatter import (
            scatter_k_descale,
            scatter_kv_payload,
        )

        scatter_kv_payload(k_int8, k_nz, (pages, pos))
        scatter_kv_payload(v_int8, v_nz, (pages, pos))
        scatter_k_descale(k_descale_tok, k_descale, (pages, pos))

        notify_kv_cache_written()
        return query, key, value, output

    def _layer_v_scale(self, layer) -> torch.Tensor:
        """Static per-head V scale for the given attention layer.

        Reads layer.v_cache_scale (the fa_v.scale calibration channel) and
        falls back to a capture-safe cached ones tensor when the checkpoint
        carries no calibrated keys.
        """
        scale = getattr(layer, "v_cache_scale", None) if layer is not None else None
        if scale is not None and scale.numel() == self.num_kv_heads:
            return scale.data.to(torch.float32)
        device = scale.device if scale is not None else torch.device("npu", torch.npu.current_device())
        if self._ones_v_scale is None or self._ones_v_scale.device != device:
            self._ones_v_scale = torch.ones(self.num_kv_heads, dtype=torch.float32, device=device)
        return self._ones_v_scale

    # ------------------------------------------------------------------
    # read path: one QFA call per step for the whole batch
    # ------------------------------------------------------------------
    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not supported for AscendQFA3Int8Impl")
        if attn_metadata is None:
            return output.fill_(0)
        if self.sliding_window is not None:
            raise NotImplementedError("A3 QFA INT8 does not support sliding-window attention.")
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER_DECODER):
            raise NotImplementedError(f"A3 QFA INT8 does not support attn_type={self.attn_type}.")
        if len(kv_cache) != 3:
            raise RuntimeError(
                f"A3 QFA INT8 requires a (k, k_descale, v) packet cache tuple, got length {len(kv_cache)}."
            )

        num_tokens = attn_metadata.num_actual_tokens
        k_nz, k_descale_4d, v_nz = kv_cache
        # The operator expects the 3-D (Bn, N, Bs) descale; the trailing
        # singleton exists only for Mooncake's per-block shape dispatch.
        k_descale = k_descale_4d.squeeze(-1)

        # One resolution per step: the write path and the attention call
        # consume the same per-layer V scale.
        v_scale = self._layer_v_scale(layer)

        # KV-sharing consumer layers reuse another layer's cache; writing
        # their (dummy) K/V would corrupt the shared slots.
        if (
            (num_tokens > 0 or attn_metadata.pcp_partitioned)
            and key is not None
            and value is not None
            and self.kv_sharing_target_layer_name is None
        ):
            self.reshape_and_cache(query, key, value, kv_cache, attn_metadata, output, v_scale=v_scale)

        if num_tokens <= 0:
            # Idle ranks still participate in PCP cache writes and the layerwise load gate.
            with attention_transfer_window():
                return output

        # Attention on the quantized cache.
        import flashinfer

        q_int8, q_descale = torch_npu.npu_dynamic_quant(query[:num_tokens], dst_type=torch.int8)
        q_descale_nt = q_descale.t().contiguous()  # NT: (Q_N, Q_T)

        p_scale = self._capture_safe_constants(query.device)

        cu_seqlens_q, seqused_kv = self._step_lengths(attn_metadata, num_tokens)
        max_seqlen_q = attn_metadata.max_query_len or num_tokens
        mask_mode = QFA_MASK_NO_MASK if max_seqlen_q == 1 else QFA_MASK_CAUSAL
        batch_size = cu_seqlens_q.shape[0] - 1
        cu_seqlens_q = cu_seqlens_q[: batch_size + 1]
        seqused_kv = seqused_kv[:batch_size]
        with attention_transfer_window():
            options = self._step_qfa_options(attn_metadata, cu_seqlens_q, seqused_kv, max_seqlen_q, mask_mode)
            paged_metadata = self._step_paged_metadata(attn_metadata, options)
            attn_out, _ = flashinfer.quant_flash_attn(
                q_int8,
                k_nz,
                v_nz,
                q_descale_nt,
                k_descale,
                v_scale,
                block_table=self._qfa_block_table(attn_metadata, batch_size),
                p_scale=p_scale,
                metadata=paged_metadata,
                softmax_scale=self.scale,
                win_left=-1,
                win_right=-1,
                **options,
            )
            output[:num_tokens] = attn_out.view(num_tokens, self.num_heads, self.head_size)
            return output

    def _qfa_block_table(self, attn_metadata, batch_size: int) -> torch.Tensor:
        """block_table at kernel-block granularity, passed through.

        vLLM encodes block_tables/slot_mapping at the KV-cache storage
        granularity, which already equals the QFA kernel block, so the
        table is forwarded as-is -- only sliced to the real batch and cast
        to int32. Re-verify the shared granularity whenever the vLLM base
        changes it.
        """
        return attn_metadata.block_tables[:batch_size].to(torch.int32)
