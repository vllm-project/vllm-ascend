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
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionType  # type: ignore[import-not-found]

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackendImpl,
    AscendMetadata,
)
from vllm_ascend.attention.utils import (
    KVCacheRuntimeShapes,
    is_pcp_enabled,
    notify_kv_cache_written,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    attention_transfer_window,
)
from vllm_ascend.ops.triton.qfa_kv_scatter import _is_pow2
from vllm_ascend.worker.utils import make_page_strided_cache_view

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import AttentionSpec

QFA_INT8_GQA_QUANT_MODE = 12
QFA_INT8_SCALE_LEVEL = 127.0
QFA_MASK_NO_MASK = 0
QFA_MASK_CAUSAL = 3
QFA_INT8_NZ_DIM_FRAG = 32
QFA_MAX_DMA_HEADS = 1 + 65535 // (256 * 2 // 32)


def qfa_int8_packet_section_sizes(num_kv_heads: int, block_size: int, head_dim: int) -> tuple[int, int, int]:
    """Element counts per paged packet in physical order: K, K_descale, V.

    K/V payloads live in the operator's PA_NZ 5-D shape
    ``(Bn, N, D//32, Bs, 32)``; the K descale is a ``(Bn, N, Bs)`` FP32
    section. All three are strided views over one raw allocation per layer.
    """
    if head_dim % QFA_INT8_NZ_DIM_FRAG:
        raise ValueError(f"QFA INT8 packet requires head_dim divisible by {QFA_INT8_NZ_DIM_FRAG}, got {head_dim}.")
    if block_size <= 0:
        raise ValueError("QFA INT8 packet requires a positive block size.")
    kv_elems = num_kv_heads * block_size * head_dim
    kd_elems = num_kv_heads * block_size
    return kv_elems, kd_elems, kv_elems


def qfa_int8_page_size_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Bytes per paged packet: K + V INT8 payloads plus the FP32 K descale."""

    k_elems, kd_elems, v_elems = qfa_int8_packet_section_sizes(num_kv_heads, block_size, head_dim)
    # INT8 payload = 1 byte/elem; FP32 descale = 4 bytes/elem.
    return k_elems + v_elems + 4 * kd_elems


def qfa_int8_cache_spec(spec: "AttentionSpec") -> "AttentionSpec":
    """Budget the K descale into the page so the planner sizes the pool.

    Mirrors mxfp_cache_spec: keep the real D and the scheduler block size,
    raise ``state_content_bytes`` so the packet's extra FP32 section is
    accounted for in page_size_bytes.

    The packet geometry is validated here, at planning time, so unsupported
    shapes fail at startup instead of at the first cache write: the head
    size must be a multiple of the 32-byte lane width (the packet layout),
    and the KV head count and fragment count (head_size // 32) must be
    powers of two -- the latter comes from the scatter kernels' ``tl.arange``
    ranges, not from the attention operator itself.
    """
    num_frags = spec.head_size // 32
    if spec.head_size % 32 or not (_is_pow2(spec.num_kv_heads) and _is_pow2(num_frags)):
        raise ValueError(
            "QFA INT8 requires a multiple-of-32 head size (the packet's 32-byte "
            "lanes) and power-of-two KV head and fragment counts (head_size // 32, "
            "from the scatter kernels' tl.arange ranges, not the attention operator): "
            f"got heads={spec.num_kv_heads}, head_size={spec.head_size}."
        )
    packet_bytes = qfa_int8_page_size_bytes(spec.num_kv_heads, spec.block_size, spec.head_size)
    content_bytes = packet_bytes // (spec.block_size * spec.num_kv_heads)
    return replace(spec, dtype=torch.int8, state_content_bytes=content_bytes)


def qfa_int8_packet_shapes(
    num_kernel_blocks: int, num_kv_heads: int, head_dim: int, block_size: int
) -> KVCacheRuntimeShapes:
    nz_shape = (num_kernel_blocks, num_kv_heads, head_dim // QFA_INT8_NZ_DIM_FRAG, block_size, QFA_INT8_NZ_DIM_FRAG)
    descale_shape = (num_kernel_blocks, num_kv_heads, block_size, 1)
    return nz_shape, descale_shape, nz_shape


def qfa_int8_paged_cache_views(
    raw_tensor: torch.Tensor,
    num_kernel_blocks: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    *,
    page_stride_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three strided views over one raw INT8 allocation, PA_NZ contract.

    Returns ``(k_nz, k_descale, v_nz)``:
    - ``k_nz``/``v_nz``: ``(Bn, N, D//32, Bs, 32)`` INT8 (QFA layout_kv PA_NZ)
    - ``k_descale``: ``(Bn, N, Bs, 1)`` FP32 (trailing singleton keeps the
      per-block shape 3-D for MooncakeConnectorV2's standard HND dispatch)
    """
    if raw_tensor.ndim != 1 or raw_tensor.dtype != torch.int8 or raw_tensor.stride(0) != 1:
        raise ValueError("QFA INT8 raw cache must be a contiguous 1-D int8 view.")
    if num_kernel_blocks <= 0:
        raise ValueError("QFA INT8 cache requires at least one kernel block.")

    k_elems, kd_elems, v_elems = qfa_int8_packet_section_sizes(num_kv_heads, block_size, head_dim)
    payload_bytes = k_elems + 4 * kd_elems + v_elems
    pitch = payload_bytes if page_stride_bytes is None else page_stride_bytes
    if pitch < payload_bytes or raw_tensor.numel() < num_kernel_blocks * pitch:
        raise ValueError("QFA INT8 raw cache or physical page pitch is smaller than the packet.")
    # FP32 section alignment: k_elems is a multiple of head_dim (>=32), and the
    # pitch is a sum of 4-byte-multiple sections, so both divide by 4 exactly.
    if k_elems % 4 or pitch % 4:
        raise ValueError("QFA INT8 packet sections must be 4-byte aligned for the FP32 descale view.")
    # The raw cache can be a narrow view into a bigger group-packed storage
    # (vLLM #51718 packs all group layers into one tensor), so the base offset
    # may be nonzero; the FP32 descale view needs it 4-byte aligned.
    base_offset = raw_tensor.storage_offset()
    if base_offset % 4:
        raise ValueError("QFA INT8 raw cache base offset must be 4-byte aligned for the FP32 descale view.")

    k_shape, kd_shape, v_shape = qfa_int8_packet_shapes(num_kernel_blocks, num_kv_heads, head_dim, block_size)
    return (
        make_page_strided_cache_view(raw_tensor, k_shape, torch.int8, pitch, 0),
        make_page_strided_cache_view(raw_tensor, kd_shape, torch.float32, pitch, k_elems),
        make_page_strided_cache_view(raw_tensor, v_shape, torch.int8, pitch, k_elems + 4 * kd_elems),
    )


class AscendQFA3Int8Impl(AscendAttentionBackendImpl):
    """INT8 KV cache backend computed by the A3 QFA paged operator.

    Activated by ``--kv-cache-dtype int8`` plus the checkpoint's
    ``QK_INT8_DYNAMIC_V_INT8`` quant_type alone (no recipe gate, the mxfp8
    precedent). Structure mirrors the C8-MXFP backend with INT8 semantics:

    - Cache: one raw INT8 allocation per layer, packet-packed
      ``[K(PA_NZ) | K_descale(FP32, (Bn,N,Bs)) | V(PA_NZ)]`` built by
      :func:`qfa_int8_paged_cache_views`.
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
        self._plan_op = None
        if get_ascend_config().qfa_fuse_metadata_v6:
            self._init_plan_op()
        logger.info_once(
            "A3 QFA INT8 KV cache attention enabled (--kv-cache-dtype "
            "int8 with the QK_INT8_DYNAMIC_V_INT8 quant_type); one QFA "
            "call per step for decode and prefill alike."
        )
        # Capture-safe constant: created lazily on first use (the eager
        # warmup run always precedes graph capture) and then reused at a
        # stable address -- replaying a graph must never repeat a
        # host->device copy (aclrtMemcpy is rejected in GLOBAL capture).
        self._p_scale = None
        self._ones_v_scale = None

    def _init_plan_op(self):
        from vllm_ascend.utils import enable_custom_op

        if (self.num_kv_heads, self.head_size) != (1, 256) or not 0 < self.num_heads <= QFA_MAX_DMA_HEADS:
            return
        if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "qfa_quant_cache_plan_v6"):
            raise RuntimeError("qfa_fuse_metadata_v6 requires the A3 QFA extension. Rebuild vllm-ascend or disable it.")
        import flashinfer

        if getattr(flashinfer, "__version__", None) != "0.1.0.dev0":
            raise RuntimeError("qfa_fuse_metadata_v6 requires FlashInfer Ascend 0.1.0.dev0 with paged V6")
        self._plan_cores = getattr(torch.npu.get_device_properties(torch.npu.current_device()), "cube_core_num", 0)
        if not self._plan_cores or not 0 < self._plan_cores <= 48:
            raise RuntimeError("qfa_fuse_metadata_v6 requires the AIC count in [1, 48]")
        self._plan_op = torch.ops._C_ascend.qfa_quant_cache_plan_v6

    def _validate_supported_config(self) -> None:
        """Reject unsupported combinations up front (review findings).

        Each check turns a combination the packed path cannot serve into an
        actionable startup error instead of a cryptic operator or numerics
        failure later in the serve path.
        """
        if is_pcp_enabled(self.vllm_config):
            raise NotImplementedError(
                "A3 QFA INT8 does not support prefill context parallelism: the "
                "packed write path scatters only the local rank's K/V, while the "
                "regular GQA path gathers the other ranks' K/V first."
            )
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
        cu_seqlens_q: torch.Tensor,
        seqused_kv: torch.Tensor,
        max_seqlen_q: int,
        mask_mode: int,
    ) -> torch.Tensor:
        """Per-step V6 paged metadata, shared across layers.

        Builds the metadata tensor via ``quant_flash_attn_metadata`` with the
        same geometry as the upcoming main call (lengths, heads, mask and
        layouts must match). The op runs inside the captured graph through
        the step cache, so replayed graphs re-derive the plan from the actual
        per-step lengths.
        """
        cache = self._step_cache(attn_metadata)
        meta = cache.get("paged_metadata")
        if meta is None:
            import flashinfer

            options = self._step_qfa_options(attn_metadata, cu_seqlens_q, seqused_kv, max_seqlen_q, mask_mode)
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
        num_actual_tokens = attn_metadata.num_actual_tokens
        if key is None or value is None or num_actual_tokens == 0:
            return query, key, value, output

        if len(kv_cache) != 3:
            raise RuntimeError(
                f"A3 QFA INT8 requires a (k, k_descale, v) packet cache tuple, got length {len(kv_cache)}."
            )
        k_nz, k_descale, v_nz = kv_cache

        # Per-token-head dynamic K quantization: payload + FP32 descale [T, N].
        k_int8, k_descale_tok = torch_npu.npu_dynamic_quant(key[:num_actual_tokens], dst_type=torch.int8)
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
        v_int8 = torch_npu.npu_quantize(value[:num_actual_tokens], v_scale, None, torch.int8, axis=1, div_mode=True)

        slot_mapping = attn_metadata.slot_mapping[:num_actual_tokens]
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

    def _write_with_plan(self, metadata, args):
        """First cache producer only. Later layers reuse this step's V6 packet."""
        cache = self._step_cache(metadata)
        if "paged_metadata" in cache:
            return None
        starts, lengths = metadata.query_start_loc_gpu, metadata.seq_lens_gpu
        if starts is None or lengths is None or starts.ndim != 1 or lengths.ndim != 1:
            return None
        batch = starts.numel() - 1
        max_q = metadata.max_query_len or metadata.num_actual_tokens
        max_kv = int(self.vllm_config.model_config.max_model_len)
        if (
            not 1 <= batch <= 256
            or lengths.numel() < batch
            or not 0 < max_kv <= 1048576
            or (max_q != 1 and max_q < 32)
            or any(
                t.dtype != torch.int32 or t.device != args[0].device or not t.is_contiguous() for t in (starts, lengths)
            )
        ):
            return None
        q8, scales, packet = self._plan_op(*args, starts, lengths[:batch], max_q, max_kv, self._plan_cores)
        cache["lengths"] = (packet[8192 : 8193 + batch], packet[8456 : 8456 + batch])
        cache["paged_metadata"] = packet[:8192].view(2, 4096)
        return q8, scales

    def _try_fused_write(self, query, key, value, v_scale, kv_cache, metadata):
        n = metadata.num_actual_tokens
        k_nz = kv_cache[0]
        slots = metadata.slot_mapping[:n]
        if (
            k_nz.shape[3] != 128
            or k_nz.stride(0) % QFA_INT8_NZ_DIM_FRAG
            or k_nz.storage_offset() % QFA_INT8_NZ_DIM_FRAG
            or slots.dtype not in (torch.int32, torch.int64)
            or not slots.is_contiguous()
            or n > 0xFFFFFFFF // (self.num_heads * 256)
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (query, key, value))
        ):
            return None
        args = (query[:n], key[:n], value[:n], v_scale, slots, *kv_cache)
        cache = self._step_cache(metadata)
        if cache.get("fused_v6"):
            return torch.ops._C_ascend.qfa_quant_cache_slots(*args)
        result = self._write_with_plan(metadata, args)
        if result is not None:
            cache["fused_v6"] = True
        return result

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
        if num_tokens <= 0:
            # The window contract holds on an idle step too: a layer that
            # returns without recording its load gate leaves the layerwise
            # pool waiting for it. attention_v1.forward_impl() enters the
            # window before its own zero-token return for the same reason.
            with attention_transfer_window():
                return output

        k_nz, k_descale_4d, v_nz = kv_cache
        # The operator expects the 3-D (Bn, N, Bs) descale; the trailing
        # singleton exists only for Mooncake's per-block shape dispatch.
        k_descale = k_descale_4d.squeeze(-1)

        # One resolution per step: the write path and the attention call
        # consume the same per-layer V scale.
        v_scale = self._layer_v_scale(layer)

        # KV-sharing consumer layers reuse another layer's cache; writing
        # their (dummy) K/V would corrupt the shared slots.
        prepared = None
        if key is not None and value is not None and self.kv_sharing_target_layer_name is None:
            if getattr(self, "_plan_op", None) is not None:
                prepared = self._try_fused_write(query, key, value, v_scale, kv_cache, attn_metadata)
            if prepared is None:
                self.reshape_and_cache(query, key, value, kv_cache, attn_metadata, output, v_scale=v_scale)
            else:
                notify_kv_cache_written()

        import flashinfer

        if prepared is None:
            q_int8, q_descale = torch_npu.npu_dynamic_quant(query[:num_tokens], dst_type=torch.int8)
            q_descale_nt = q_descale.t().contiguous()
        else:
            q_int8, q_descale_nt = prepared

        p_scale = self._capture_safe_constants(query.device)

        cu_seqlens_q, seqused_kv = self._step_lengths(attn_metadata, num_tokens)
        max_seqlen_q = attn_metadata.max_query_len or num_tokens
        mask_mode = QFA_MASK_NO_MASK if max_seqlen_q == 1 else QFA_MASK_CAUSAL
        batch_size = cu_seqlens_q.shape[0] - 1
        cu_seqlens_q = cu_seqlens_q[: batch_size + 1]
        seqused_kv = seqused_kv[:batch_size]
        with attention_transfer_window():
            # The metadata op and the main call must see the same geometry
            # (lengths, heads, mask, layouts); both consume these slices.
            paged_metadata = self._step_paged_metadata(attn_metadata, cu_seqlens_q, seqused_kv, max_seqlen_q, mask_mode)

            options = self._step_qfa_options(attn_metadata, cu_seqlens_q, seqused_kv, max_seqlen_q, mask_mode)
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
