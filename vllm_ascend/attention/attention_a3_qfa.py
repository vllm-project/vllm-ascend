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

``--kv-cache-dtype int8_qfa`` is the sole entry: the KV cache is packet-
packed INT8 (PA_NZ paged K/V, TND Q with NT q_descale, per-token K
descale stored per page, per-head static V descale). One QFA call per
step covers decode and prefill alike.
"""

import re

import torch
import torch_npu
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType  # type: ignore[import-not-found]

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendMetadata,
)
from vllm_ascend.attention.qfa_int8_cache import qfa_physical_block_table
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.utils import QFA_INT8_KV_CACHE_DTYPE, logger

QFA_INT8_GQA_QUANT_MODE = 12
QFA_INT8_SCALE_LEVEL = 127.0
QFA_MASK_NO_MASK = 0
QFA_MASK_CAUSAL = 3


class AscendQFAInt8MetadataBuilder(AscendAttentionMetadataBuilder):
    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        # mask_mode and max_seqlen_q are launch-time scalars. A maskless
        # single-token graph must never replay a multi-token verification.
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE


class AscendQFAInt8Backend(AscendAttentionBackend):
    """Standard GQA using PA_NZ INT8 K/V on A2/A3."""

    supported_kv_cache_dtypes = [QFA_INT8_KV_CACHE_DTYPE]
    supported_dtypes = [torch.bfloat16]

    @staticmethod
    def get_builder_cls():
        return AscendQFAInt8MetadataBuilder

    @staticmethod
    def get_impl_cls():
        return AscendQFA3Int8Impl


class AscendQFA3Int8Impl(AscendAttentionBackendImpl):
    """INT8 KV cache backend computed by the A3 QFA paged operator.

    Activated by ``--kv-cache-dtype int8_qfa`` alone (no recipe gate, the
    mxfp8 precedent). Structure mirrors the C8-MXFP backend with INT8
    semantics:

    - Cache: one raw INT8 allocation per layer, packet-packed
      ``[K(PA_NZ) | K_descale(FP32, (Bn,N,Bs)) | V(PA_NZ)]`` built by
      :func:`qfa_int8_paged_cache_views`.
    - Write path (reshape_and_cache): Q/K per-token-head dynamic
      quantization (``npu_dynamic_quant``), V static per-head
      (layer.v_cache_scale, the fa_v.scale calibration channel); K/V
      payloads and the K descale scattered by the triton kernels in
      ``qfa_kv_scatter``, which write only the addressed bytes of the
      strided packet views.
    - Read path: one QFA call per step for the whole batch (decode and
      prefill alike; the causal mask covers decode rows too).

    Precondition violations fail fast (unsupported model shapes must not
    silently detour to a different numerics path).
    """

    _logged = False
    # Operator-contract mode decided once at the first eager warmup call:
    # "metadata" (V6 paged metadata from quant_flash_attn_metadata, the new
    # contract) or "none" (the retired metadata=None contract). Shared by
    # every layer in the process; warmup always precedes graph capture.
    _paged_metadata_mode: str | None = None

    def __init__(
        self,
        num_heads,
        head_size,
        scale,
        num_kv_heads,
        alibi_slopes,
        sliding_window,
        kv_cache_dtype,
        logits_soft_cap,
        attn_type,
        kv_sharing_target_layer_name,
        sinks=None,
        **kwargs,
    ) -> None:
        if logits_soft_cap or alibi_slopes is not None or sinks is not None:
            raise NotImplementedError("QFA INT8 does not implement logits soft caps, ALiBi or attention sinks.")
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            sinks=sinks,
            **kwargs,
        )
        parallel = self.vllm_config.parallel_config
        if parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
            raise NotImplementedError("QFA INT8 requires PCP=1 and DCP=1.")
        if self.attn_type != AttentionType.DECODER or self.sliding_window is not None:
            raise NotImplementedError("QFA INT8 requires full causal decoder attention.")
        if self.head_size <= 0 or self.head_size > 256 or self.head_size % 32:
            raise ValueError("QFA INT8 PA_NZ requires a head dimension divisible by 32 and at most 256.")
        if not AscendQFA3Int8Impl._logged:
            logger.info(
                "A3 QFA INT8 KV cache attention enabled "
                "(--kv-cache-dtype int8_qfa); one QFA call per step for "
                "decode and prefill alike. KV written via the triton "
                "scatter kernels over the packet views."
            )
            AscendQFA3Int8Impl._logged = True
        # Capture-safe constant: created lazily on first use (the eager
        # warmup run always precedes graph capture) and then reused at a
        # stable address -- replaying a graph must never repeat a
        # host->device copy (aclrtMemcpy is rejected in GLOBAL capture).
        self._p_scale = None
        self._ones_v_scale = None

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
        key = ("lengths", num_tokens)
        lengths = cache.get(key)
        if lengths is None:
            starts = attn_metadata.query_start_loc_gpu.clamp(min=0, max=num_tokens).cummax(dim=0).values.to(torch.int32)
            batch = starts.shape[0] - 1
            used = attn_metadata.seq_lens_gpu[:batch].clamp(min=1).to(torch.int32)
            # The graph runner can append a synthetic padding request to
            # query_start_loc while retaining only the actual KV lengths.
            if used.shape[0] < batch:
                used = torch.cat((used, used.new_ones(batch - used.shape[0])))
            lengths = (starts, used)
            cache[key] = lengths
        return lengths

    def _step_paged_metadata(
        self,
        attn_metadata: AscendMetadata,
        cu_seqlens_q: torch.Tensor,
        seqused_kv: torch.Tensor,
        max_seqlen_q: int,
        mask_mode: int,
    ) -> torch.Tensor | None:
        """Per-step V6 paged metadata (new operator contract), shared across layers.

        Builds the metadata tensor via ``quant_flash_attn_metadata`` with the
        same geometry as the upcoming main call (lengths, heads, mask and
        layouts must match). The op runs inside the captured graph through
        the step cache, so replayed graphs re-derive the plan from the actual
        per-step lengths.

        Contract transition: the first eager warmup call decides the mode
        once per process. When the installed operator package still speaks
        the old contract (its metadata op rejects the INT8 paged mode), stay
        on ``metadata=None`` and log once.
        """
        if type(self)._paged_metadata_mode == "none":
            return None
        from cann_ops_transformer import ops

        build_metadata = getattr(ops, "quant_flash_attn_metadata", None)
        if build_metadata is None:
            if type(self)._paged_metadata_mode == "metadata":
                raise RuntimeError("QFA metadata operator disappeared after warmup.")
            type(self)._paged_metadata_mode = "none"
            logger.info_once("A3 QFA INT8 uses the legacy metadata=None operator contract.")
            return None
        cache = self._step_cache(attn_metadata)
        key = ("paged_metadata", self.num_heads, self.num_kv_heads, self.head_size, max_seqlen_q, mask_mode)
        meta = cache.get(key)
        if meta is not None:
            return meta
        try:
            meta = build_metadata(
                num_heads_q=self.num_heads,
                num_heads_kv=self.num_kv_heads,
                head_dim=self.head_size,
                quant_mode=QFA_INT8_GQA_QUANT_MODE,
                cu_seqlens_q=cu_seqlens_q,
                seqused_kv=seqused_kv,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=int(self.vllm_config.model_config.max_model_len),
                mask_mode=mask_mode,
                win_left=-1,
                win_right=-1,
                layout_q="TND",
                layout_q_descale="NT",
                layout_kv="PA_NZ",
                layout_out="TND",
            )
        except (RuntimeError, ValueError) as exc:
            # Old packages may expose the metadata op for other quant modes.
            # A shape, OOM or launch error must never change the worker ABI.
            if not self._legacy_metadata_error(exc):
                raise
            type(self)._paged_metadata_mode = "none"
            logger.info_once("A3 QFA INT8 uses the legacy metadata=None operator contract.")
            return None
        if meta is None:
            raise RuntimeError("The QFA metadata operator returned an empty plan.")
        cache[key] = meta
        return meta

    def _legacy_metadata_error(self, exc):
        if type(self)._paged_metadata_mode is not None or torch.npu.is_current_stream_capturing():
            return False
        message = str(exc).lower()
        if "paged int8 qfa does not support metadata" in message:
            return True
        mode = r"quant[_ ]mode\s*[:=]?\s*(?:12|int8)\b"
        return (
            re.search(rf"(?:unsupported\s+{mode}|{mode}\s+(?:is\s+)?(?:not supported|unsupported))", message)
            is not None
        )

    def _step_slot_index(self, attn_metadata: AscendMetadata, slot_mapping: torch.Tensor):
        """slot -> (page, pos) index tensors for the packet writes, once."""
        cache = self._step_cache(attn_metadata)
        block_size = self._kernel_block_size()
        key = ("slot_index", block_size)
        slot_index = cache.get(key)
        if slot_index is None:
            safe = slot_mapping.to(torch.long).clamp(min=0)
            slot_index = (safe // block_size, safe % block_size)
            cache[key] = slot_index
        return slot_index

    def _kernel_block_size(self) -> int:
        if self.key_cache is None:
            raise RuntimeError("A3 QFA INT8 requires bound caches before slot indexing.")
        return self.key_cache.shape[3]  # NZ view (Bn, N, Df, Bs, 32)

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
        # (layer.v_cache_scale, ones fallback for uncalibrated weights).
        v_scale = self._layer_v_scale(attn_metadata)
        v_int8 = torch.clamp(
            torch.round(value[:num_actual_tokens].float() / v_scale.view(1, -1, 1)),
            -QFA_INT8_SCALE_LEVEL,
            QFA_INT8_SCALE_LEVEL,
        ).to(torch.int8)

        slot_mapping = attn_metadata.slot_mapping[:num_actual_tokens]
        pages, pos = self._step_slot_index(attn_metadata, slot_mapping)

        # Padded rows arrive clamped to slot 0 (null block), keeping shapes
        # static for aclgraph capture.
        from vllm_ascend.ops.triton.qfa_kv_scatter import (
            scatter_k_descale,
            scatter_kv_payload,
        )

        scatter_kv_payload(k_int8, k_nz, (pages, pos))
        scatter_kv_payload(v_int8, v_nz, (pages, pos))
        scatter_k_descale(k_descale_tok, k_descale, (pages, pos))

        from vllm_ascend.attention.utils import notify_kv_cache_written

        notify_kv_cache_written(self._layer_name)
        return query, key, value, output

    def _layer_v_scale(self, attn_metadata: AscendMetadata) -> torch.Tensor:
        """Static per-head V scale for the current layer.

        Reads layer.v_cache_scale when present (fa_v.scale channel; per-head
        [Hkv] after Step 3's weights) and falls back to a ones tensor when
        the checkpoint carries no calibrated keys. The fallback tensor is
        cached (capture-safe); with the fa_v weights in place this branch
        never runs.
        """
        layer = getattr(attn_metadata, "qfa_int8_current_layer", None)
        if self.kv_sharing_target_layer_name is not None:
            # V bytes were quantized by the cache owner, whose calibrated
            # descale can differ from this consumer layer's calibration.
            layer = self.vllm_config.compilation_config.static_forward_context[self.kv_sharing_target_layer_name]
        scale = getattr(layer, "v_cache_scale", None) if layer is not None else None
        if scale is not None:
            if scale.numel() != self.num_kv_heads:
                raise ValueError("QFA V descale must contain exactly one FP32 scale per local KV head.")
            return scale.to(torch.float32).reshape(-1)
        device = torch.device("npu", torch.npu.current_device())
        if self._ones_v_scale is None or self._ones_v_scale.device != device:
            logger.warning_once("QFA INT8 is using uncalibrated unit V scales; no per-head fa_v.scale was loaded.")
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
        if not attn_metadata.causal or getattr(attn_metadata, "diffusion_causal", None) is not None:
            raise NotImplementedError("QFA INT8 requires full causal decoder attention.")
        if query.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
            raise ValueError("A2/A3 QFA INT8 requires BF16 queries and output.")
        if len(kv_cache) != 3:
            raise RuntimeError(
                f"A3 QFA INT8 requires a (k, k_descale, v) packet cache tuple, got length {len(kv_cache)}."
            )

        self._layer_name = layer.layer_name
        # Expose the layer for the write path's V scale resolution.
        attn_metadata.qfa_int8_current_layer = layer

        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens <= 0:
            return output

        k_nz, _, v_nz = kv_cache
        self.key_cache = k_nz
        self.value_cache = v_nz

        # KV-sharing consumer layers reuse another layer's cache; writing
        # their (dummy) K/V would corrupt the shared slots.
        if key is not None and value is not None and self.kv_sharing_target_layer_name is None:
            self.reshape_and_cache(query, key, value, kv_cache, attn_metadata, output)

        elif self.is_kv_producer and attn_metadata.reshape_cache_event is not None:
            attn_metadata.reshape_cache_event.record()

        with attention_transfer_window():
            return self._read_qfa(query, attn_metadata, kv_cache, output, num_tokens)

    def _read_qfa(self, query, attn_metadata, kv_cache, output, num_tokens):
        # hicann/ops-transformer@91de0d9959ab57be7fcbef8b0592d16c242c5955:
        # quant_flash_attn_tiling_a8c8.cpp reads independent K/V/K-descale strides;
        # quant_flash_attn_a8c8_cube.h uses them with the actual block table.
        k_nz, k_descale, v_nz = kv_cache
        from cann_ops_transformer.ops import quant_flash_attn

        q_int8, q_descale = torch_npu.npu_dynamic_quant(query[:num_tokens], dst_type=torch.int8)
        q_descale_nt = q_descale.t().contiguous()  # NT: (Q_N, Q_T)

        v_scale = self._layer_v_scale(attn_metadata)
        # Cached capture-safe constant: torch.tensor(..., device=npu) is a
        # host->device copy, rejected under aclgraph capture (GLOBAL mode);
        # the eager warmup run that always precedes capture creates it once.
        p_scale = self._capture_safe_constants(query.device)

        cu_seqlens_q, seqused_kv = self._step_lengths(attn_metadata, num_tokens)
        max_seqlen_q = attn_metadata.max_query_len or num_tokens
        mask_mode = QFA_MASK_NO_MASK if max_seqlen_q == 1 else QFA_MASK_CAUSAL
        batch_size = cu_seqlens_q.shape[0] - 1
        cu_seqlens_q = cu_seqlens_q[: batch_size + 1]
        seqused_kv = seqused_kv[:batch_size]
        # The metadata op and the main call must see the same geometry
        # (lengths, heads, mask, layouts); both consume these slices.
        paged_metadata = self._step_paged_metadata(attn_metadata, cu_seqlens_q, seqused_kv, max_seqlen_q, mask_mode)

        args = (q_int8, k_nz, v_nz, q_descale_nt, k_descale, v_scale, QFA_INT8_GQA_QUANT_MODE)
        options = dict(
            block_table=self._qfa_block_table(attn_metadata, batch_size),
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            p_scale=p_scale,
            metadata=paged_metadata,
            softmax_scale=self.scale,
            mask_mode=mask_mode,
            win_left=-1,
            win_right=-1,
            max_seqlen_q=max_seqlen_q,
            # Contract: an int upper bound on the real max KV length ("not
            # smaller than the actual max"); the -1 default produces
            # corrupted numerics, and a per-step .item() is a D2H sync that
            # graph capture rejects -- pin the model-length constant.
            max_seqlen_kv=int(self.vllm_config.model_config.max_model_len),
            layout_q="TND",
            layout_q_descale="NT",
            layout_kv="PA_NZ",
            layout_out="TND",
            return_softmax_lse=False,
        )
        try:
            attn_out, _ = quant_flash_attn(*args, **options)
        except RuntimeError as exc:
            # Some A3 packages export the newer planner, while their main
            # arch22 tiler explicitly rejects a non-null metadata operand.
            if paged_metadata is None or not self._legacy_metadata_error(exc):
                raise
            options["metadata"] = None
            attn_out, _ = quant_flash_attn(*args, **options)
            type(self)._paged_metadata_mode = "none"
            logger.info_once("A3 QFA INT8 uses the legacy metadata=None operator contract.")
        if type(self)._paged_metadata_mode is None:
            type(self)._paged_metadata_mode = "metadata"
            logger.info_once("A3 QFA INT8 uses the V6 paged metadata operator contract.")
        output[:num_tokens] = attn_out.view(num_tokens, self.num_heads, self.head_size)
        return output

    def _qfa_block_table(self, attn_metadata, batch_size: int) -> torch.Tensor:
        table_grain, packet_grain = attn_metadata.qfa_table_block_size, self._kernel_block_size()
        cache = self._step_cache(attn_metadata)
        key = ("block_table", batch_size, table_grain, packet_grain)
        if key not in cache:
            table = attn_metadata.block_tables[:batch_size]
            if table.shape[0] < batch_size:
                table = torch.cat((table, table.new_zeros((batch_size - table.shape[0], table.shape[1]))))
            cache[key] = qfa_physical_block_table(table, table_grain, packet_grain)
        return cache[key]
