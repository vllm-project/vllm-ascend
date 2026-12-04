# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend Kimi K3 delta attention with TP x PCP head-sharded state."""

from copy import copy
from dataclasses import replace
from functools import wraps
from os import getenv

import torch
import torch_npu
from einops import rearrange
from fla_npu.ops.ascendc import causal_conv1d_fn, causal_conv1d_update
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import divide, get_pcp_group, tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import replace_parameter
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm.models.kimi_k3.nvidia.kda import (
    KimiK3DeltaAttention,
    _KimiGDNMergedColumnParallelLinear,
    _make_decode_conv1d_weight_loader,
)
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNHostMetadataBackend,
    AscendGDNHostMetadataBuilder,
    GDNDecodeMetadata,
    _build_actual_seq_lengths,
)
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_gproj_tp_group, get_qkv_iproj_tp_group
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.models.glm5next.kda_input_projection_tp import KDAInputProjectionTPLayout
from vllm_ascend.ops.full_kda import full_kda_verify
from vllm_ascend.ops.head_parallel import (
    HeadParallelColumnLinear,
    HeadParallelMergedColumnLinear,
    HeadParallelRowLinear,
    get_head_parallel_rank,
    get_head_parallel_size,
)
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords
from vllm_ascend.ops.linear_op import KimiOProjMMReduceScatterOp, OProjRowParallelOp
from vllm_ascend.ops.mega_kda import (
    MEGA_KDA_CONV_WIDTH,
    MEGA_KDA_HEAD_DIM,
    load_mega_kda,
    load_upstream_mega_kda,
    run_mega_kda,
    run_upstream_mega_kda,
)
from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin
from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import (
    AscendW4A8MXFPDynamicLinearMethod,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_NZ,
    ensure_nd_weight,
    npu_stream_switch,
)

_PACKED_CONV_WEIGHT_NAME = "ascend_conv1d_weight"
_F_PROJ_SHARD_ID = 1
_KDA_BFG_STREAM: torch.npu.Stream | None = None


def _kda_bfg_stream() -> torch.npu.Stream:
    """Share one persistent auxiliary stream across KDA layers."""
    global _KDA_BFG_STREAM
    if _KDA_BFG_STREAM is None:
        _KDA_BFG_STREAM = torch_npu.npu.Stream()
    return _KDA_BFG_STREAM


def _split_mega_decode_prefill(metadata):
    """Separate leading ordinary decodes from the builder's prepared prefill chunk."""
    rows, tokens = metadata.num_decodes, metadata.num_decode_tokens
    if rows != tokens or metadata.num_spec_decodes:
        raise ValueError("The KDA metadata builder must place one-token ordinary decodes before long prefills")
    phase = metadata.non_spec_prefill_metadata
    conv = phase.causal_conv1d
    decode = copy(metadata)
    decode.num_prefills = decode.num_prefill_tokens = 0
    decode.num_actual_tokens = tokens
    decode.non_spec_state_indices_tensor = metadata.non_spec_state_indices_tensor[:rows]
    decode.non_spec_query_start_loc = conv.query_start_loc[: rows + 1]
    decode.non_spec_decode_metadata = GDNDecodeMetadata(
        causal_conv1d=replace(
            conv,
            query_start_loc=decode.non_spec_query_start_loc,
            cache_indices=conv.cache_indices[:rows],
            initial_state_mode=None,
            output_buffer=None,
        ),
        actual_seq_lengths=_build_actual_seq_lengths(decode.non_spec_query_start_loc, rows),
    )

    prefill = copy(metadata)
    prefill.num_decodes = prefill.num_decode_tokens = 0
    prefill.num_actual_tokens = metadata.num_actual_tokens - tokens
    prefill.non_spec_state_indices_tensor = metadata.prefill_state_indices
    prefill.non_spec_query_start_loc = metadata.prefill_query_start_loc
    prefill.has_initial_state = metadata.prefill_has_initial_state
    prefill.non_spec_prefill_metadata = replace(
        phase,
        causal_conv1d=replace(
            conv,
            query_start_loc=metadata.prefill_query_start_loc,
            cache_indices=conv.cache_indices[rows:],
            initial_state_mode=metadata.prefill_has_initial_state,
            output_buffer=None,
        ),
    )
    return decode, prefill


class KimiKDAInputParallelLinear(_KimiGDNMergedColumnParallelLinear, HeadParallelMergedColumnLinear):
    def __init__(self, input_size: int, output_sizes: list[int], tp_size: int, **kwargs) -> None:
        # Keep upstream replication/padding setup; the next MRO class allocates
        # its merged projection using the combined TP/PCP rank.
        super().__init__(input_size, output_sizes, replicated_shard_id=4, tp_size=tp_size, **kwargs)


class _KDAFusedBFGLinear(MergedColumnParallelLinear):
    """Pack beta, an offline-composed F projection, and the output gate."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        tp_size: int,
        quant_config,
        prefix: str,
        head_parallel: bool = False,
    ) -> None:
        projection_size = num_heads * head_dim
        if head_parallel:
            # Explicit head-parallel ranks bypass the merged and stacked
            # constructors. Keep their checkpoint metadata in sync.
            self.padding_size = 0
            self.output_sizes = [num_heads, projection_size, projection_size]
            self.shard_ids = tuple(range(len(self.output_sizes)))
            ColumnParallelLinear.__init__(
                self,
                hidden_size,
                sum(self.output_sizes),
                tp_rank=get_head_parallel_rank(),
                tp_size=tp_size,
                bias=False,
                quant_config=quant_config,
                prefix=prefix,
            )
            self.loaded_shard_ids: dict[str, set[str | int]] = {}
        else:
            super().__init__(
                input_size=hidden_size,
                output_sizes=[num_heads, projection_size, projection_size],
                bias=False,
                quant_config=quant_config,
                prefix=prefix,
            )
        if self.tp_size != tp_size:
            raise ValueError(f"KDA fused BFG TP mismatch: layer={self.tp_size}, attention={tp_size}")
        local_projection_size = projection_size // tp_size
        self.f_a_weight = nn.Parameter(
            self.weight.new_empty((head_dim, hidden_size)),
            requires_grad=False,
        )
        self.f_b_weight = nn.Parameter(
            self.weight.new_empty((local_projection_size, head_dim)),
            requires_grad=False,
        )
        self.f_a_weight.weight_loader = self._load_f_a_weight
        self.f_b_weight.weight_loader = self._load_f_b_weight
        self._f_a_loaded = False
        self._f_b_loaded = False

    def _load_f_a_weight(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        del loaded_shard_id
        if param.shape != loaded_weight.shape:
            raise ValueError(
                "KDA f_a_proj checkpoint shape mismatch: "
                f"expected {tuple(param.shape)}, got {tuple(loaded_weight.shape)}"
            )
        param.data.copy_(loaded_weight)
        self._f_a_loaded = True
        self._maybe_fuse_f_proj()

    def _load_f_b_weight(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        del loaded_shard_id
        if loaded_weight.shape == param.shape:
            local_weight = loaded_weight
        else:
            expected_shape = (param.shape[0] * self.tp_size, param.shape[1])
            if loaded_weight.shape != expected_shape:
                raise ValueError(
                    "KDA f_b_proj checkpoint shape mismatch: "
                    f"expected {expected_shape} or {tuple(param.shape)}, "
                    f"got {tuple(loaded_weight.shape)}"
                )
            local_weight = loaded_weight.narrow(
                0,
                self.tp_rank * param.shape[0],
                param.shape[0],
            )
        param.data.copy_(local_weight)
        self._f_b_loaded = True
        self._maybe_fuse_f_proj()

    @torch.no_grad()
    def _maybe_fuse_f_proj(self) -> None:
        if not self._f_a_loaded or not self._f_b_loaded:
            return
        output_dim = getattr(self.weight, "output_dim", None)
        if output_dim is None:
            raise ValueError("KDA fused f_proj requires an output-sharded parameter")
        shard_offset = sum(self.output_sizes[:_F_PROJ_SHARD_ID]) // self.tp_size
        shard_size = self.output_sizes[_F_PROJ_SHARD_ID] // self.tp_size
        param_shard = self.weight.narrow(output_dim, shard_offset, shard_size)
        fused_weight = torch.matmul(
            self.f_b_weight.float(),
            self.f_a_weight.float(),
        ).to(dtype=param_shard.dtype)
        if fused_weight.shape != param_shard.shape:
            raise ValueError(
                "KDA composed f_proj shape mismatch: "
                f"expected {tuple(param_shard.shape)}, got {tuple(fused_weight.shape)}"
            )
        param_shard.copy_(fused_weight)
        # F is composed locally, so its rows never pass through the merged loader.
        # Older loaders only accept a shard ID and do not track loaded parameters.
        if hasattr(self, "validate_shard_id") and hasattr(self, "pop_missing_shards"):
            self.validate_shard_id(_F_PROJ_SHARD_ID, self.weight)


def _normalize_causal_cache_indices(cache_indices: torch.Tensor) -> torch.Tensor:
    """Normalize vLLM cache indices to one index per request."""
    if cache_indices.dim() == 1:
        return cache_indices.contiguous()
    if cache_indices.dim() == 2:
        return cache_indices[:, 0].contiguous()
    raise ValueError(f"KDA causal cache_indices must be 1D or 2D, got shape={tuple(cache_indices.shape)}")


def _prepare_beta(
    beta: torch.Tensor,
    num_actual_tokens: int,
    *,
    is_preprocessed: bool = False,
) -> torch.Tensor:
    """Slice beta and apply sigmoid unless the auxiliary stream already did."""
    beta = beta[:, :num_actual_tokens]
    return beta if is_preprocessed else beta.float().sigmoid()


class KimiKDAHostMetadataBuilder(PCPRecurrentMetadataBuilderMixin, AscendGDNHostMetadataBuilder):
    pass


class KimiKDAHostMetadataBackend(AscendGDNHostMetadataBackend):
    @staticmethod
    def get_builder_cls():
        return KimiKDAHostMetadataBuilder

    @classmethod
    def supports_pcp(cls) -> bool:
        return True


class KimiKDARecoverSSMMetadataBackend(KimiKDAHostMetadataBackend):
    @staticmethod
    def get_builder_cls():
        from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder

        return AscendKimiKDARecoverSSMMetadataBuilder


class AscendKimiK3DeltaAttention(KimiK3DeltaAttention):
    """Kimi K3 KDA using AscendC prefill and recurrent kernels."""

    conv1d: ColumnParallelLinear
    recoverssm_records: AscendKDARecords | None

    # Worker startup prepares this layer after KV-cache binding.
    _requires_kda_state_copy = True
    use_contiguous_conv_indices = True
    _mega_kda_op = None
    _mega_kda_mix = False
    _full_kda_op = None

    def __init__(self, config, vllm_config, prefix: str = "") -> None:
        quant_config = getattr(vllm_config, "quant_config", None)
        uses_mixed_projection = bool(
            quant_config is not None
            and getattr(
                quant_config,
                "uses_kimi_k3_mixed_kda_projection",
                lambda _prefix: False,
            )(f"{prefix}.in_proj_qkvgfab")
        )
        super().__init__(config, vllm_config, prefix)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        self.pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
        self.pcp_group = get_pcp_group() if self.pcp_size > 1 else None
        self.pcp_rank = self.pcp_group.rank_in_group if self.pcp_group is not None else 0
        if self.pcp_size > 1:
            self._init_pcp_projections(vllm_config, prefix)
        if self.recoverssm_records is not None:
            del self.recoverssm_records
            self.recoverssm_records = AscendKDARecords.allocate(
                vllm_config.scheduler_config.max_num_seqs,
                self.local_num_heads,
                self.spec_query_len,
                self.head_dim,
                vllm_config.model_config.dtype,
                self.conv1d.weight.device,
            )
        self.uses_mixed_projection = uses_mixed_projection
        self._ascend_kda_state_copy = None
        self.qkv_layout: KDAInputProjectionTPLayout | None = None
        fine_tp = getattr(vllm_config, "additional_config", {}).get("finegrained_tp_config", {})
        qkv_size = int(fine_tp.get("qkv_iproj_tensor_parallel_size", 1))
        gate_size = int(fine_tp.get("gproj_tensor_parallel_size", 1))
        mega_config = get_ascend_config().kda_backend_config
        self._mega_kda_mix = mega_config.backend == "mega_recurrent_kda_mx"
        full_kda = mega_config.backend == "mega_recurrent_kda"
        if mega_config.backend != "native":
            if max(qkv_size, gate_size, int(fine_tp.get("oproj_tensor_parallel_size", 1))) > 1:
                raise ValueError("MegaKDA requires ordinary QKV, gate, and output projections.")
            if (
                (not self._mega_kda_mix and self.use_recoverssm != full_kda)
                or not uses_mixed_projection
                or self.pcp_size != 1
                or self.head_dim != MEGA_KDA_HEAD_DIM
                or self.conv_size != MEGA_KDA_CONV_WIDTH
                or self.gate_lower_bound is None
                or self.model_config.dtype != torch.bfloat16
            ):
                raise ValueError("MegaKDA requires BF16 activations, mixed KDA projection, and unsharded PCP states")
            assert mega_config.operator_package_dir is not None
            if full_kda:
                if self.tp_size != 1:
                    raise ValueError("Full MegaRecurrentKda requires a complete per-rank attention layer")
                self._full_kda_op = load_mega_kda(mega_config.operator_package_dir, "npu_mega_recurrent_kda_v2")
            elif self._mega_kda_mix:
                if self.hidden_size != 7168 or self.o_proj.bias is not None or self.o_norm.bias is not None:
                    raise ValueError("MegaRecurrentKda requires H=7168 and bias-free output norm and projection")
                if self.o_proj.custom_op is not None and not isinstance(
                    self.o_proj.custom_op, KimiOProjMMReduceScatterOp
                ):
                    raise ValueError("MegaRecurrentKda requires the original TP group for the output projection")
                self._mega_kda_op = load_upstream_mega_kda(mega_config.operator_package_dir)
            else:
                self._mega_kda_op = load_mega_kda(mega_config.operator_package_dir)
        if qkv_size > 1 or gate_size > 1:
            if not uses_mixed_projection:
                raise ValueError("Kimi projection TP requires the mixed QKV/BF16 gate checkpoint format.")
            if not config.linear_attn_config.get("use_full_rank_gate", False):
                raise ValueError("Kimi projection TP requires full-rank output gates.")
            for name, size in (("qkv_iproj_tensor_parallel_size", qkv_size), ("gproj_tensor_parallel_size", gate_size)):
                if size > 1 and self.num_heads % size:
                    raise ValueError(f"{name} must divide the KDA head count ({self.num_heads}).")
            qkv_group = get_qkv_iproj_tp_group() if qkv_size > 1 else None
            gate_group = get_gproj_tp_group() if gate_size > 1 else None
            self.in_proj_qkvgfab = HeadParallelMergedColumnLinear(
                self.hidden_size,
                [self.projection_size] * 3,
                tp_group=qkv_group,
                bias=False,
                gather_output=False,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_qkv",
            )
            self.in_proj_padding = 0
            self.b_proj = HeadParallelColumnLinear(
                self.hidden_size,
                self.num_heads,
                tp_group=qkv_group,
                bias=False,
                gather_output=False,
                quant_config=None,
                prefix=f"{prefix}.b_proj",
            )
            self.f_a_proj = HeadParallelColumnLinear(
                self.hidden_size,
                self.head_dim,
                tp_group=None,
                bias=False,
                gather_output=False,
                quant_config=None,
                prefix=f"{prefix}.f_a_proj",
            )
            self.f_b_proj = HeadParallelColumnLinear(
                self.head_dim,
                self.projection_size,
                tp_group=None,
                bias=False,
                gather_output=False,
                quant_config=None,
                prefix=f"{prefix}.f_b_proj",
            )
            self.g_proj = HeadParallelColumnLinear(
                self.hidden_size,
                self.projection_size,
                tp_group=gate_group,
                bias=False,
                gather_output=False,
                quant_config=None,
                prefix=f"{prefix}.g_proj",
            )
            self.qkv_layout = KDAInputProjectionTPLayout(qkv_group, self.num_heads, self.head_dim)
            self.gate_layout = KDAInputProjectionTPLayout(gate_group, self.num_heads, self.head_dim)
        elif uses_mixed_projection:
            # vLLM 0.27 packs all KDA input projections into one linear.  A
            # QuaRot checkpoint instead stores q/k/v as W8A8 and keeps B/F/G
            # in floating point. Split those precision groups so DynamicQuant
            # can overlap the composed BFG projection.
            merged_linear_cls = HeadParallelMergedColumnLinear if self.pcp_size > 1 else MergedColumnParallelLinear
            self.in_proj_qkvgfab = merged_linear_cls(
                self.hidden_size,
                [self.projection_size] * 3,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_qkv",
            )
            if self._mega_kda_mix or full_kda:
                quant = self.in_proj_qkvgfab.quant_method
                inner = getattr(quant, "quant_method", quant)
                if not isinstance(inner, AscendW8A8MXFP8DynamicLinearMethod):
                    raise ValueError("The mixed MegaKDA kernel requires E4M3FN MXFP8 QKV weights")
                if inner.group_size != 32 or int(inner.dynamic_mx_quant_scale_alg) not in (0, 1):
                    raise ValueError("MegaRecurrentKda requires MXFP8 group size 32 and scale algorithm 0 or 1")
                self.in_proj_qkvgfab._mega_kda_mx_qkv = self._mega_kda_mix
                self.in_proj_qkvgfab._full_kda_prepare = full_kda
                self._mega_kda_scale_alg = int(inner.dynamic_mx_quant_scale_alg)
            del self.f_b_proj
            self.fused_bfg_proj = _KDAFusedBFGLinear(
                hidden_size=self.hidden_size,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                tp_size=self.tp_size,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj_gfab",
                head_parallel=self.pcp_size > 1,
            )
            self._fused_bfg_output_sizes = (
                self.local_num_heads,
                self.local_projection_size,
                self.local_projection_size,
            )
            if self._mega_kda_mix or full_kda:
                if self.fused_bfg_proj.weight.dtype != torch.bfloat16 or self.o_proj.weight.dtype != torch.bfloat16:
                    raise ValueError("MegaRecurrentKda requires BF16 decay, beta, gate and output projection weights")
                self.fused_bfg_proj.skip_weight_nz_conversion = True
                self.o_proj.skip_weight_nz_conversion = True
            if self._mega_kda_mix:
                self.register_buffer(
                    "_mega_output_norm_weight",
                    torch.empty_like(self.o_norm.weight, dtype=torch.float32),
                    persistent=False,
                )
        # Upstream's FusedRMSNormGated constructor defaults to 1e-5, while
        # Kimi K3 checkpoints use the model-configured RMS epsilon (1e-6 for
        # the production checkpoint). Preserve the checkpoint contract used
        # by the validated v0.26 implementation.
        self.o_norm.eps = config.rms_norm_eps
        # vLLM keeps the checkpoint-compatible FP32 [3C, 1, W] weight, while
        # fla_npu causal_conv1d consumes an activation-dtype [W, 3C]
        # tensor. Materialize that kernel layout once after weight loading.
        self.register_parameter(
            _PACKED_CONV_WEIGHT_NAME,
            nn.Parameter(
                torch.empty(
                    self.conv_size,
                    3 * self.local_projection_size,
                    dtype=self.model_config.dtype,
                    device=self.conv1d.weight.device,
                ),
                requires_grad=False,
            ),
        )
        original_process_weights = self.conv1d.quant_method.process_weights_after_loading

        @wraps(original_process_weights)
        def process_weights_and_pack(*args, **kwargs):
            result = original_process_weights(*args, **kwargs)
            self._pack_conv_weights()
            self._prepare_g_proj_kn_nz()
            if self._mega_kda_mix:
                self._mega_output_norm_weight.copy_(self.o_norm.weight.detach())
            return result

        self.conv1d.quant_method.process_weights_after_loading = process_weights_and_pack

    @torch.no_grad()
    def _prepare_g_proj_kn_nz(self) -> None:
        """Prepare lossless BF16 KN->FRACTAL_NZ weight for KDA g_proj on Ascend 950DT."""
        g_proj = getattr(self, "g_proj", None)
        if not is_950() or g_proj is None or self.qkv_layout is None:
            return
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

        if (
            type(getattr(g_proj, "quant_method", None)) is not AscendUnquantizedLinearMethod
            or getattr(g_proj, "bias", None) is not None
            or g_proj.weight.is_meta
            or g_proj.weight.data.ndim != 2
            or g_proj.weight.data.dtype != torch.bfloat16
            or g_proj.weight.data.device.type != "npu"
        ):
            return
        kn_nz_buf = getattr(g_proj, "_bf16_kn_nz_buf", None)
        if kn_nz_buf is not None:
            # Reuse Commit 23's shared KN->FRACTAL_NZ buffer (updated in-place on RL reload) to avoid HBM duplication.
            g_proj._kn_nz_weight = kn_nz_buf
            return
        w_nd = ensure_nd_weight(g_proj.weight.data)
        w_kn_nz = torch_npu.npu_format_cast(w_nd.t().contiguous(), ACL_FORMAT_FRACTAL_NZ)
        existing = getattr(g_proj, "_kn_nz_weight", None)
        if existing is not None and existing.shape == w_kn_nz.shape:
            existing.copy_(w_kn_nz)
        else:
            g_proj._kn_nz_weight = w_kn_nz

    def _init_pcp_projections(self, vllm_config, prefix: str) -> None:
        """Bind every KDA head parameter and cache to the same TP x PCP shard."""
        self.tp_size = get_head_parallel_size(vllm_config.parallel_config)
        self.tp_rank = get_head_parallel_rank()
        self.local_num_heads = divide(self.num_heads, self.tp_size)
        self.local_projection_size = divide(self.projection_size, self.tp_size)
        local_output_size = 4 * self.local_projection_size + self.head_dim + self.local_num_heads
        alignment = (
            128
            if isinstance(self.quant_config, ModelOptMixedPrecisionConfig)
            and self.quant_config._resolve_quant_algo(f"{prefix}.in_proj_qkvgfab") == "FP8_PB_WO"
            else 16
        )
        self.in_proj_padding = -local_output_size % alignment
        output_sizes = [self.projection_size] * 4 + [self.head_dim, self.num_heads]
        self.in_proj_qkvgfab = KimiKDAInputParallelLinear(
            self.hidden_size,
            output_sizes,
            self.tp_size,
            padding_size=self.in_proj_padding,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.in_proj_qkvgfab",
        )
        self.f_b_proj = HeadParallelColumnLinear(
            self.head_dim,
            self.projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(torch.empty(self.local_projection_size, dtype=torch.float32))
        self.dt_bias.weight_loader = self._head_weight_loader
        self.A_log = nn.Parameter(torch.empty(self.local_num_heads, dtype=torch.float32))
        self.A_log.weight_loader = self._head_weight_loader
        self.conv1d = HeadParallelColumnLinear(
            self.conv_size,
            3 * self.projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        self.conv1d.weight.weight_loader = _make_decode_conv1d_weight_loader(
            [self.projection_size] * 3,
            self.tp_size,
            self.tp_rank,
            None,
        )
        self.o_proj = HeadParallelRowLinear(
            self.projection_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )

    def _head_weight_loader(self, param, loaded_weight) -> None:
        # A_log checkpoints may use [1, 1, H, 1] or [H].
        loaded_weight = loaded_weight.reshape(-1)
        default_weight_loader(param, loaded_weight.narrow(0, self.tp_rank * param.numel(), param.numel()))

    def get_attn_backend(self) -> type[AttentionBackend]:
        if self.use_recoverssm:
            return KimiKDARecoverSSMMetadataBackend
        return KimiKDAHostMetadataBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        if self._full_kda_op is not None:
            return self._forward_full_kda(hidden_states, positions)
        if self.qkv_layout is not None:
            return self._forward_local_tp(hidden_states)
        if self.pcp_size > 1:
            hidden_states = torch.ops.vllm.pcp_gather_tokens(hidden_states, self.pcp_size, self.prefix)
        output = self._forward_projections(hidden_states, positions)
        if self.pcp_size > 1:
            output = torch.ops.vllm.pcp_scatter_tokens(output, self.pcp_size, self.prefix)
        return output

    @eager_break_during_capture
    def _forward_full_kda(self, hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        all_metadata = get_forward_context().attn_metadata
        meta = all_metadata.get(self.prefix) if isinstance(all_metadata, dict) else None
        commit = getattr(meta, "recoverssm_context", None)
        if (
            meta is None
            or not meta.num_spec_decodes
            or meta.num_prefills
            or meta.num_decodes
            or getattr(commit, "normalized_key_base_addrs", None) is None
            or getattr(commit, "decay_base_addrs", None) is None
        ):
            return self._forward_projections(hidden, positions)
        wait_for_kv_layer_from_connector(self.prefix)
        output = full_kda_verify(self, self._full_kda_op, hidden, meta, self.get_parameter(_PACKED_CONV_WEIGHT_NAME))
        maybe_save_kv_layer_to_connector("", [])
        return output

    def _forward_local_tp(self, hidden: torch.Tensor) -> torch.Tensor:
        layout = self.qkv_layout
        assert layout is not None
        owner, capacity = layout.prepare_input(hidden)
        if capacity == 0:
            return torch.empty_like(hidden)

        main = torch.npu.current_stream()
        aux = _kda_bfg_stream()
        q_hidden = owner
        gather_work = None
        if layout.group is not None:
            if get_mrv2_in_profile_run():
                # Use the coordinator's synchronous gather during memory profiling.
                q_hidden = layout.group.all_gather(owner, dim=0)
            else:
                q_hidden, gather_work = all_gather_async(owner, layout.group)
        forget = self.f_b_proj(self.f_a_proj(owner)[0])[0]
        if gather_work is not None:
            gather_work.wait()

        quantized = self._quantize_fused_qkv(q_hidden)
        qkv = self._matmul_fused_qkv(quantized)
        beta = self.b_proj(q_hidden)[0]
        core_out = hidden.new_zeros((1, capacity, self.local_num_heads, self.head_dim))

        gate_layout = self.gate_layout
        fused_gn_op = getattr(getattr(torch.ops, "_C_ascend", None), "fused_transpose_gated_rmsnorm", None)
        o_custom_op = getattr(self.o_proj, "custom_op", None)
        o_norm_act = getattr(self.o_norm, "activation", "sigmoid")
        use_fused_post_norm = (
            fused_gn_op is not None
            and gate_layout.group is not None
            and isinstance(o_custom_op, OProjRowParallelOp)
            and o_custom_op.input_is_parallel
            and o_custom_op.tp_size == gate_layout.size
            and o_custom_op.input_size_per_partition == gate_layout.width
            and self.head_dim == 128
            and 0 < gate_layout.heads <= 12
            and hidden.dtype == torch.bfloat16
            and getattr(self.o_norm, "bias", None) is None
            and getattr(self.o_norm, "norm_before_gate", True)
            and o_norm_act in ("sigmoid", "silu", "swish")
            and self.o_norm.weight.dtype in (torch.float32, torch.bfloat16)
            and self._mega_kda_op is None
        )
        # Eliminate core_out ZerosLike strictly when paired with fused_transpose_gated_rmsnorm,
        # which explicitly zeroes all padded tokens >= num_actual_tokens.
        if use_fused_post_norm:
            core_out = hidden.new_empty((1, capacity, self.local_num_heads, self.head_dim))
        else:
            core_out = hidden.new_zeros((1, capacity, self.local_num_heads, self.head_dim))

        gate_hidden = owner
        if gate_layout.group is layout.group:
            gate_hidden = q_hidden
        elif gate_layout.group is not None:
            gate_hidden = gate_layout.group.all_gather(owner, dim=0)

        packed_qkv_beta = None
        qkv_beta_ready = None
        if layout.group is not None:
            if qkv.dtype != beta.dtype:
                raise RuntimeError("Kimi QKV/beta exchange requires equal raw projection dtypes.")
            fast_concat_op = getattr(getattr(torch.ops, "_C_ascend", None), "fast_concat_qkv_beta", None)
            if (
                fast_concat_op is not None
                and qkv.dtype == torch.bfloat16
                and qkv.dim() == 2
                and beta.dim() == 2
                and qkv.shape[0] == beta.shape[0]
                and qkv.shape[1] > 0
                and qkv.shape[1] % 16 == 0
                and beta.shape[1] >= 12
                and beta.shape[1] % 2 == 0
                and qkv.shape[1] + beta.shape[1] <= 7680
            ):
                packed_qkv_beta = fast_concat_op(qkv.contiguous(), beta.contiguous())
            else:
                packed_qkv_beta = torch.cat((qkv, beta), dim=-1)
            if getenv("HCCL_OP_EXPANSION_MODE") not in ("AIV", "AIV_ONLY"):
                # The exchange must wait for packing, and can start while G runs on main.
                qkv_beta_ready = main.record_event()
        g_kn_nz = getattr(self.g_proj, "_kn_nz_weight", None)
        if g_kn_nz is not None and getattr(self.g_proj, "bias", None) is None:
            gate = torch.matmul(gate_hidden, g_kn_nz)
        else:
            gate = self.g_proj(gate_hidden)[0]
        if gate_layout.group is not None:
            gate = gate.contiguous()
        received_packed = None
        if packed_qkv_beta is not None:
            if qkv_beta_ready is not None:
                with npu_stream_switch(aux):
                    aux.wait_event(qkv_beta_ready)
                    packed_qkv_beta.record_stream(aux)
                    received = layout.all_to_all(packed_qkv_beta)
                main.wait_stream(aux)
                received.record_stream(main)
            else:
                received = layout.all_to_all(packed_qkv_beta)
            received_packed = received
        else:
            beta = beta.unsqueeze(0)
        forget = forget.view(1, capacity, self.num_heads, self.head_dim)

        received_gate = gate if gate_layout.group is None else None

        def launch_gate_exchange():
            nonlocal received_gate
            with npu_stream_switch(aux):
                # Only the G exchange forks after convolution, alongside the recurrent kernel.
                aux.wait_stream(main)
                gate.record_stream(aux)
                received_gate = gate_layout.all_to_all(gate)

        norm_input = self._forward_core(
            qkv,
            forget,
            beta,
            core_out,
            launch_gate=launch_gate_exchange if gate_layout.group is not None else None,
            received_packed_qkv_beta=received_packed,
            packed_qkv_layout=layout if received_packed is not None else None,
            packed_capacity=capacity,
        )
        if gate_layout.group is not None:
            if received_gate is None:
                # An idle owner still owes its peers their gate shards.
                launch_gate_exchange()
            main.wait_stream(aux)
            assert received_gate is not None
            received_gate.record_stream(main)
        if use_fused_post_norm:
            assert received_gate is not None and fused_gn_op is not None and isinstance(o_custom_op, OProjRowParallelOp)
            recv_gate_4d = received_gate.view(
                gate_layout.size, capacity, gate_layout.heads, gate_layout.head_dim
            ).contiguous()
            if norm_input is not None:
                send_buf = fused_gn_op(
                    norm_input.contiguous(),
                    recv_gate_4d,
                    self.o_norm.weight,
                    int(norm_input.shape[1]),
                    float(self.o_norm.eps),
                    o_norm_act in ("silu", "swish"),
                )
                maybe_save_kv_layer_to_connector("", [])
            else:
                send_buf = fused_gn_op(
                    core_out,
                    recv_gate_4d,
                    self.o_norm.weight,
                    0,
                    float(self.o_norm.eps),
                    o_norm_act in ("silu", "swish"),
                )
            projected = o_custom_op.apply_from_send_buf(send_buf.reshape(-1), capacity)[0]
            return projected[: hidden.shape[0]]
        if norm_input is not None:
            assert received_gate is not None
            owner_gate = gate_layout.restore_gate(received_gate, capacity)
            self.o_norm.forward_oot(norm_input, owner_gate[: norm_input.shape[1]], out=core_out)
            maybe_save_kv_layer_to_connector("", [])
        projected = self.o_proj(core_out.reshape(capacity, -1))[0]
        return projected[: hidden.shape[0]]

    def _forward_projections(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self._mega_kda_mix:
            output = torch.empty_like(hidden_states)
            self._forward_upstream_mega_kda(hidden_states, output)
            # Kimi's decoder can own this reduction itself, or delegate it to
            # the O projection. Preserve that choice after the fused local GEMM.
            if isinstance(self.o_proj.custom_op, KimiOProjMMReduceScatterOp):
                return sp_reduce_scatter(output)
            if self.o_proj.tp_size > 1 and self.o_proj.reduce_results:
                return tensor_model_parallel_all_reduce(output)
            return output
        if self.uses_mixed_projection:
            num_tokens = hidden_states.size(0)
            mixed_qkv, beta, g1, g2 = self._run_overlapped_qkv_bfg(hidden_states)
            core_attn_out = torch.empty(
                (1, num_tokens, self.local_num_heads, self.head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._forward(
                mixed_qkv=mixed_qkv,
                g1=g1,
                g2=g2,
                beta=beta,
                core_attn_out=core_attn_out,
                beta_is_preprocessed=not self.use_recoverssm and self._mega_kda_op is None,
            )
            core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
            return self.o_proj(core_attn_out)[0]
        return super().forward(hidden_states, positions)

    @eager_break_during_capture
    def _forward_upstream_mega_kda(self, hidden_states: torch.Tensor, out: torch.Tensor) -> None:
        context = get_forward_context()
        metadata = context.attn_metadata
        if metadata is None:
            out.zero_()
            return
        attn_metadata = metadata[self.prefix]
        long_prefill = attn_metadata.num_prefill_tokens > attn_metadata.num_prefills
        decode_meta = attn_metadata
        prefill_meta = attn_metadata
        prefill_indices = None
        decode_tokens = 0
        if long_prefill and attn_metadata.num_decodes:
            # All KDA layers in this forward reuse the same metadata and
            # device plan. Its lifetime is tied to this batch context.
            views = context.additional_kwargs.setdefault("mega_kda_decode_prefill_views", {})
            key = id(attn_metadata)
            if key not in views:
                views[key] = _split_mega_decode_prefill(attn_metadata)
            decode_meta, prefill_meta = views[key]
            decode_tokens = attn_metadata.num_decode_tokens
        elif long_prefill and attn_metadata.num_spec_decodes:
            prefill_indices = attn_metadata.non_spec_token_indx
            if prefill_indices is None or attn_metadata.spec_token_indx is None:
                raise ValueError("Mixed MegaRecurrentKda batches require speculative and non-speculative token indices")
            prefill_indices = prefill_indices.long()
            # Keep the builder's device-side conv/chunk plans. Only the
            # host dispatch counts and masks change for the compact prefill.
            prefill_meta = copy(attn_metadata)
            prefill_meta.num_actual_tokens = prefill_indices.numel()
            prefill_meta.num_spec_decodes = prefill_meta.num_spec_decode_tokens = 0
            prefill_meta.spec_sequence_masks = None
        qkv = self.in_proj_qkvgfab
        if not getattr(qkv, "_mxfp8_transformed", False):
            raise RuntimeError("MegaRecurrentKda QKV weight post-processing has not completed")
        bfg = self.fused_bfg_proj
        beta_weight, _, gate_weight = bfg.weight.split(self._fused_bfg_output_sizes)
        weights = dict(
            qkv_projection_weight=qkv.weight,
            qkv_projection_weight_scale=qkv.weight_scale,
            qkv_scale_alg=self._mega_kda_scale_alg,
            decay_projection_a_weight=bfg.f_a_weight,
            decay_projection_b_weight=bfg.f_b_weight,
            beta_projection_weight=beta_weight,
            output_gate_projection_weight=gate_weight,
            output_norm_weight=self._mega_output_norm_weight,
            output_projection_weight=self.o_proj.weight,
            conv1d_weight=self.get_parameter(_PACKED_CONV_WEIGHT_NAME),
            a_log=self.A_log.reshape(self.local_num_heads),
            dt_bias=self.dt_bias.view(self.local_num_heads, self.head_dim),
        )
        wait_for_kv_layer_from_connector(self.prefix)
        if not long_prefill or attn_metadata.num_spec_decodes or decode_tokens:
            decode_input = hidden_states[:decode_tokens] if decode_tokens else hidden_states
            decode_out = out[:decode_tokens] if decode_tokens else out
            decode_out.copy_(
                run_upstream_mega_kda(
                    self,
                    self._mega_kda_op,
                    decode_meta,
                    decode_input,
                    weights,
                    only_spec=long_prefill and bool(attn_metadata.num_spec_decodes),
                )
            )
        if long_prefill:
            prefill = (
                hidden_states[decode_tokens:]
                if prefill_indices is None
                else hidden_states.index_select(0, prefill_indices)
            )
            mixed_qkv, beta, g1, g2 = self._run_overlapped_qkv_bfg(prefill)
            core = prefill.new_empty((1, prefill.size(0), self.local_num_heads, self.head_dim))
            self._forward(mixed_qkv, g1, g2, beta, core, native_prefill_metadata=prefill_meta)
            partial = self.o_proj.quant_method.apply(self.o_proj, core.reshape(-1, self.local_projection_size), None)
            if prefill_indices is None:
                out[decode_tokens:].copy_(partial)
            else:
                out.index_copy_(0, prefill_indices, partial)
        maybe_save_kv_layer_to_connector("", [])

    def _run_overlapped_qkv_bfg(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fork BFG work to an auxiliary stream and join it back to main."""
        main_stream = torch.npu.current_stream()
        bfg_stream = _kda_bfg_stream()

        hidden_states_ready = main_stream.record_event()
        hidden_states.record_stream(bfg_stream)
        with npu_stream_switch(bfg_stream):
            bfg_stream.wait_event(hidden_states_ready)
            fused_bfg = self._project_bfg(hidden_states)
            bfg_projection_ready = bfg_stream.record_event()

        quantized_qkv = self._quantize_fused_qkv(hidden_states)
        quant_ready = main_stream.record_event()

        # Stage 1 join: DynamicQuant on main overlaps the BFG GEMM on the
        # auxiliary stream, but the two Cube matmuls remain serialized.
        main_stream.wait_event(bfg_projection_ready)
        mixed_qkv = self._matmul_fused_qkv(quantized_qkv)

        with npu_stream_switch(bfg_stream):
            # Stage 2: after both first-stage branches complete, overlap the
            # QKV Cube matmul with raw-gate packing and, on the native path,
            # beta's FP32 conversion and sigmoid. Pack the F/output gates so all
            # BFG output handling occurs after the QKV matmul is enqueued.
            bfg_stream.wait_event(quant_ready)
            beta, g1, g2 = self._postprocess_bfg(fused_bfg)
            bfg_ready = bfg_stream.record_event()

        for tensor in (beta, g1, g2):
            tensor.record_stream(main_stream)
        # bfg_ready is the auxiliary stream tail. Joining that exact event is
        # required for multi-stream ACL graph capture as well as eager reuse.
        main_stream.wait_event(bfg_ready)
        return mixed_qkv, beta, g1, g2

    def _project_bfg(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.fused_bfg_proj(hidden_states)[0]

    def _postprocess_bfg(
        self,
        fused_bfg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta, raw_gate, output_gate = fused_bfg.split(
            self._fused_bfg_output_sizes,
            dim=-1,
        )
        if not self.use_recoverssm and self._mega_kda_op is None:
            beta = beta.float().sigmoid()
        beta = beta.unsqueeze(0)
        # Pack the raw gate on the auxiliary stream. This also
        # copies graph padding and precedes any mixed-token index_select.
        raw_gate = rearrange(raw_gate, "n (h d) -> 1 n h d", d=self.head_dim).contiguous()
        output_gate = rearrange(output_gate, "n (h d) -> n h d", d=self.head_dim)
        return beta, raw_gate, output_gate

    def _quantize_fused_qkv(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor]:
        quant_method = self.in_proj_qkvgfab.quant_method
        inner_quant_method = getattr(quant_method, "quant_method", quant_method)
        if (
            type(inner_quant_method) is AscendW8A8DynamicLinearMethod
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
            and hidden_states.ndim == 2
            and get_current_hardware_profile().supports(HardwareCapability.KDA_INT8_QUANT_OVERLAP)
        ):
            # Prepare on main before the BFG completion wait. apply() consumes
            # the INT8 tensor and per-token scales without quantizing again.
            prepared = inner_quant_method.prepare_input_for_overlap(self.in_proj_qkvgfab, hidden_states)
            if prepared is not None:
                return prepared
        if (
            isinstance(
                inner_quant_method,
                (
                    AscendW4A8MXFPDynamicLinearMethod,
                    AscendW8A8MXFP8DynamicLinearMethod,
                ),
            )
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
        ):
            if isinstance(inner_quant_method, AscendW8A8MXFP8DynamicLinearMethod):
                return torch_npu.npu_dynamic_mx_quant(
                    hidden_states,
                    dst_type=torch.float8_e4m3fn,
                    scale_alg=inner_quant_method.dynamic_mx_quant_scale_alg,
                )
            return torch_npu.npu_dynamic_mx_quant(
                hidden_states,
                dst_type=torch.float8_e4m3fn,
            )
        return hidden_states

    def _matmul_fused_qkv(
        self,
        qkv_input: torch.Tensor | PreparedLinearInput | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        quant_method = self.in_proj_qkvgfab.quant_method
        if quant_method is None:
            raise RuntimeError("KDA fused QKV quantization method is not initialized")
        return quant_method.apply(
            self.in_proj_qkvgfab,
            qkv_input,
            bias=None,
        )

    @staticmethod
    def _run_causal_conv1d(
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
        cache_indices = _normalize_causal_cache_indices(cache_indices)
        if run_mode == 0:
            return causal_conv1d_fn(
                mixed_qkv,
                conv_weights_t,
                None,
                conv_states=conv_state,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                has_initial_state=initial_state_mode,
                activation="silu",
                pad_slot_id=PAD_SLOT_ID,
                null_block_id=0,
            )
        if run_mode != 1:
            raise ValueError(f"Unsupported causal_conv1d run_mode: {run_mode}")

        output = torch.empty_like(mixed_qkv)
        opt_op = getattr(getattr(torch.ops, "_C_ascend", None), "causal_conv1d_update_opt", None)
        if (
            opt_op is not None
            and mixed_qkv.dtype == torch.bfloat16
            and conv_weights_t.dtype == torch.bfloat16
            and conv_state.dtype == torch.bfloat16
            and conv_weights_t.dim() == 2
            and conv_weights_t.shape[0] == 4
            and conv_weights_t.is_contiguous()
            and mixed_qkv.is_contiguous()
            and conv_state.dim() == 3
            and conv_state.stride(2) == 1
            and conv_weights_t.shape[1] % 16 == 0
        ):
            return opt_op(
                mixed_qkv,
                conv_state,
                conv_weights_t,
                None,
                query_start_loc.contiguous() if query_start_loc is not None else None,
                cache_indices.contiguous() if cache_indices is not None else None,
                num_accepted_tokens.contiguous() if num_accepted_tokens is not None else None,
                output,
                True,
                int(max_query_len),
                0,
                -(1 << 63),
                True,
            )
        return causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weights_t,
            bias=None,
            activation="silu",
            conv_state_indices=cache_indices,
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=max_query_len,
            null_block_id=0,
            out=output,
        )

    @torch.no_grad()
    def _pack_conv_weights(self) -> None:
        if self.conv1d.weight.is_meta:
            return
        packed_param = self.get_parameter(_PACKED_CONV_WEIGHT_NAME)
        packed_weight = (
            self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
            .transpose(0, 1)
            .to(device=packed_param.device, dtype=packed_param.dtype)
            .contiguous()
        )
        # replace_parameter preserves the parameter object on both supported versions.
        replace_parameter(
            self,
            _PACKED_CONV_WEIGHT_NAME,
            packed_weight,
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
        return run_recurrent_kda(
            q,
            k,
            v,
            raw_gate,
            beta,
            recurrent_state,
            cu_seqlens,
            state_indices,
            self.A_log,
            self.dt_bias,
            lower_bound=self.gate_lower_bound,
            num_accepted_tokens=num_accepted_tokens,
        )

    def _run_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        raw_gate: torch.Tensor,
        beta: torch.Tensor,
        recurrent_state: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        prebuilt_metadata,
    ) -> torch.Tensor:
        cu_seqlens = (
            prebuilt_metadata.cu_seqlens_host
            if prebuilt_metadata.cu_seqlens_kern is None
            else prebuilt_metadata.cu_seqlens_kern
        )
        # Unlike the standalone copy API, prefill requires per-request flags.
        # Missing flags must not silently preserve potentially stale cache rows.
        if has_initial_state is None:
            raise ValueError("KDA prefill requires has_initial_state metadata")
        keep = prebuilt_metadata.keep_meta
        if keep is not None:
            state_indices = state_indices[keep]
            has_initial_state = has_initial_state[keep]

        # The recurrent cache uses [H,V,K]. The fused prefill operator accepts
        # that state layout directly through state_v_first.
        state_copy = getattr(self, "_ascend_kda_state_copy", None)
        if state_copy is None or not getattr(self, "_kda_state_copy_ready", False):
            raise RuntimeError("KDA state copy requires worker cache initialization before prefill")
        initial_state_vk = state_copy.gather(recurrent_state, state_indices, has_initial_state)

        output, final_state = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            beta,
            initial_state_vk,
            cu_seqlens,
            prebuilt_metadata.chunk_indices_chunk64_host,
            self.A_log,
            self.dt_bias,
            lower_bound=self.gate_lower_bound,
        )
        state_copy.scatter(recurrent_state, final_state, state_indices)
        return output

    @eager_break_during_capture
    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        *,
        beta_is_preprocessed: bool = False,
        native_prefill_metadata: GDNAttentionMetadata | None = None,
    ) -> None:
        """Dispatch speculative, prefill, and decode tokens through KDA kernels."""
        norm_input = self._forward_core(
            mixed_qkv,
            g1,
            beta,
            core_attn_out,
            beta_is_preprocessed=beta_is_preprocessed,
            output_gate=g2,
            native_prefill_metadata=native_prefill_metadata,
        )
        if norm_input is not None:
            self.o_norm.forward_oot(norm_input, g2[: norm_input.shape[1]], out=core_attn_out)
            if native_prefill_metadata is None:
                maybe_save_kv_layer_to_connector("", [])

    def _forward_core(
        self,
        mixed_qkv,
        g1,
        beta,
        core_attn_out,
        *,
        beta_is_preprocessed=False,
        launch_gate=None,
        output_gate=None,
        native_prefill_metadata=None,
        received_packed_qkv_beta=None,
        packed_qkv_layout=None,
        packed_capacity=0,
    ):
        """Original conv/spec/recurrent dispatch, with no dependency on output G."""
        attn_metadata = native_prefill_metadata
        if attn_metadata is None:
            metadata = get_forward_context().attn_metadata
            if metadata is None:
                core_attn_out.zero_()
                return
            assert isinstance(metadata, dict)
            attn_metadata = metadata[self.prefix]
            assert isinstance(attn_metadata, GDNAttentionMetadata)
            # Keep layerwise transfer hooks inside the eager-break region.
            # The upstream dispatch owns them when it splits a mixed batch.
            wait_for_kv_layer_from_connector(self.prefix)

        if self._mega_kda_op is not None and not self._mega_kda_mix:
            if received_packed_qkv_beta is not None:
                assert packed_qkv_layout is not None
                mixed_qkv, beta = packed_qkv_layout.restore_qkv_beta(received_packed_qkv_beta, packed_capacity)
            run_mega_kda(
                self,
                self._mega_kda_op,
                attn_metadata,
                mixed_qkv,
                g1,
                output_gate,
                beta,
                core_attn_out,
                self.get_parameter(_PACKED_CONV_WEIGHT_NAME),
            )
            maybe_save_kv_layer_to_connector("", [])
            return

        num_actual_tokens = attn_metadata.num_actual_tokens
        g1 = g1[:, :num_actual_tokens]
        use_recoverssm = self.use_recoverssm
        conv_state, recurrent_state = self.kv_cache
        conv_weights_t = self.get_parameter(_PACKED_CONV_WEIGHT_NAME)
        spec_masks = attn_metadata.spec_sequence_masks
        spec_token_indices = attn_metadata.spec_token_indx
        non_spec_token_indices = attn_metadata.non_spec_token_indx

        use_spec = (
            attn_metadata.num_spec_decodes > 0 and attn_metadata.spec_state_indices_tensor is not None
            if use_recoverssm
            else spec_masks is not None
        )
        packed_conv_op = getattr(getattr(torch.ops, "_C_ascend", None), "causal_conv1d_update_packed_qkv_beta", None)
        use_packed_spec_conv = (
            received_packed_qkv_beta is not None
            and packed_qkv_layout is not None
            and packed_conv_op is not None
            and use_recoverssm
            and use_spec
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
            and num_actual_tokens > 0
            and received_packed_qkv_beta.dtype == torch.bfloat16
            and conv_weights_t.dtype == torch.bfloat16
            and conv_state.dtype == torch.bfloat16
            and conv_weights_t.dim() == 2
            and conv_weights_t.shape == (4, 3 * self.local_projection_size)
            and conv_weights_t.is_contiguous()
            and conv_state.dim() == 3
            and conv_state.stride(2) == 1
            and packed_qkv_layout.heads >= 12
            and packed_qkv_layout.heads <= 16
            and packed_qkv_layout.heads % 2 == 0
            and packed_qkv_layout.width % 16 == 0
            and (
                packed_qkv_layout.width % 768 == 0
                or packed_qkv_layout.width <= 768
                or packed_qkv_layout.width % 512 == 0
            )
            and (self.num_spec + 1) <= 16
        )

        if not use_packed_spec_conv:
            if received_packed_qkv_beta is not None:
                assert packed_qkv_layout is not None
                mixed_qkv, beta = packed_qkv_layout.restore_qkv_beta(received_packed_qkv_beta, packed_capacity)
            mixed_qkv = mixed_qkv[:num_actual_tokens]
            if use_recoverssm:
                beta = beta[:, :num_actual_tokens]
            else:
                beta = _prepare_beta(
                    beta,
                    num_actual_tokens,
                    is_preprocessed=beta_is_preprocessed,
                )

        if use_packed_spec_conv:
            mixed_spec = received_packed_qkv_beta
            raw_gate_spec = g1
            beta_spec = None
            mixed_non_spec = raw_gate_non_spec = beta_non_spec = None
        elif use_spec:
            if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                mixed_spec = mixed_qkv
                raw_gate_spec = g1
                beta_spec = beta
                mixed_non_spec = raw_gate_non_spec = beta_non_spec = None
            else:
                assert spec_token_indices is not None
                assert non_spec_token_indices is not None
                mixed_spec = mixed_qkv.index_select(0, spec_token_indices)
                raw_gate_spec = g1.index_select(1, spec_token_indices)
                beta_spec = beta.index_select(1, spec_token_indices)
                mixed_non_spec = mixed_qkv.index_select(0, non_spec_token_indices)
                raw_gate_non_spec = g1.index_select(1, non_spec_token_indices)
                beta_non_spec = beta.index_select(1, non_spec_token_indices)
        else:
            mixed_spec = raw_gate_spec = beta_spec = None
            mixed_non_spec = mixed_qkv
            raw_gate_non_spec = g1
            beta_non_spec = beta

        core_spec = None
        if mixed_spec is not None:
            spec_meta = attn_metadata.spec_decode_metadata
            assert spec_meta is not None
            spec_conv_meta = spec_meta.spec_causal_conv1d
            if use_packed_spec_conv:
                assert packed_qkv_layout is not None and packed_conv_op is not None
                recv_3d = received_packed_qkv_beta.view(packed_qkv_layout.size, packed_capacity, -1).contiguous()
                mixed_spec_full, beta_spec_full = packed_conv_op(
                    recv_3d,
                    conv_state,
                    conv_weights_t,
                    spec_conv_meta.query_start_loc.contiguous(),
                    spec_conv_meta.cache_indices.contiguous() if spec_conv_meta.cache_indices is not None else None,
                    (
                        spec_conv_meta.num_accepted_tokens.contiguous()
                        if spec_conv_meta.num_accepted_tokens is not None
                        else None
                    ),
                    packed_qkv_layout.heads,
                    packed_qkv_layout.head_dim,
                    True,
                    0,
                    int(self.num_spec + 1),
                )
                mixed_spec = mixed_spec_full[:num_actual_tokens]
                beta_spec = beta_spec_full[:, :num_actual_tokens]
            else:
                mixed_spec = self._run_causal_conv1d(
                    mixed_spec,
                    conv_weights_t,
                    conv_state,
                    spec_conv_meta.query_start_loc,
                    spec_conv_meta.cache_indices,
                    None,
                    run_mode=1,
                    max_query_len=self.num_spec + 1,
                    num_accepted_tokens=spec_conv_meta.num_accepted_tokens,
                )
            q_spec, k_spec, v_spec = (
                rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim) for x in mixed_spec.chunk(3, dim=-1)
            )
            assert raw_gate_spec is not None and beta_spec is not None
            assert attn_metadata.spec_query_start_loc is not None
            assert attn_metadata.spec_state_indices_tensor is not None
            if launch_gate is not None:
                launch_gate()
                launch_gate = None  # A mixed batch shares the same gate for both token subsets.
            if use_recoverssm:
                records = self.recoverssm_records
                if records is None:
                    raise RuntimeError("Kimi RecoverSSM verify records are not initialized")
                core_spec = kda_recoverssm_verify(
                    q_spec,
                    k_spec,
                    v_spec,
                    raw_gate_spec,
                    beta_spec,
                    self.A_log.reshape(-1),
                    self.dt_bias,
                    self.gate_lower_bound,
                    recurrent_state,
                    records.correction,
                    records.key_gate,
                    attn_metadata.spec_query_start_loc,
                    attn_metadata.spec_state_indices_tensor[:, 0],
                    self.num_spec + 1,
                    decay_cache=records.decay_cache,
                    normalized_key_cache=records.normalized_key_cache,
                    store_raw_gate=records.decay_cache is None,
                )
            else:
                core_spec = self._run_recurrent(
                    q_spec,
                    k_spec,
                    v_spec,
                    raw_gate_spec,
                    beta_spec,
                    recurrent_state,
                    attn_metadata.spec_query_start_loc,
                    attn_metadata.spec_state_indices_tensor,
                    num_accepted_tokens=spec_conv_meta.num_accepted_tokens,
                )

        core_non_spec = None
        if mixed_non_spec is not None and mixed_non_spec.shape[0] > 0:
            if attn_metadata.num_prefills > 0:
                prefill_meta = attn_metadata.non_spec_prefill_metadata
                assert prefill_meta is not None
                mixed_non_spec = self._run_causal_conv1d(
                    mixed_non_spec,
                    conv_weights_t,
                    conv_state,
                    prefill_meta.causal_conv1d.query_start_loc,
                    prefill_meta.causal_conv1d.cache_indices,
                    prefill_meta.causal_conv1d.initial_state_mode,
                    run_mode=0,
                )
            elif attn_metadata.num_decodes > 0:
                decode_meta = attn_metadata.non_spec_decode_metadata
                assert decode_meta is not None
                mixed_non_spec = self._run_causal_conv1d(
                    mixed_non_spec,
                    conv_weights_t,
                    conv_state,
                    decode_meta.causal_conv1d.query_start_loc,
                    decode_meta.causal_conv1d.cache_indices,
                    None,
                    run_mode=1,
                    max_query_len=1,
                )

            q_non_spec, k_non_spec, v_non_spec = (
                rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim) for x in mixed_non_spec.chunk(3, dim=-1)
            )
            assert raw_gate_non_spec is not None
            assert beta_non_spec is not None
            if use_recoverssm:
                beta_non_spec = beta_non_spec.float().sigmoid()

            if launch_gate is not None:
                launch_gate()

            split_non_spec = not use_spec and attn_metadata.num_prefills > 0 and attn_metadata.num_decodes > 0
            num_decode_tokens = attn_metadata.num_decode_tokens
            core_decode = None
            if split_non_spec:
                assert attn_metadata.non_spec_query_start_loc is not None
                assert attn_metadata.non_spec_state_indices_tensor is not None
                core_decode = self._run_recurrent(
                    q_non_spec[:, :num_decode_tokens],
                    k_non_spec[:, :num_decode_tokens],
                    v_non_spec[:, :num_decode_tokens],
                    raw_gate_non_spec[:, :num_decode_tokens],
                    beta_non_spec[:, :num_decode_tokens],
                    recurrent_state,
                    attn_metadata.non_spec_query_start_loc[: attn_metadata.num_decodes + 1],
                    attn_metadata.non_spec_state_indices_tensor[: attn_metadata.num_decodes],
                )

            if attn_metadata.num_prefills > 0:
                if split_non_spec:
                    q_non_spec = q_non_spec[:, num_decode_tokens:]
                    k_non_spec = k_non_spec[:, num_decode_tokens:]
                    v_non_spec = v_non_spec[:, num_decode_tokens:]
                    raw_gate_non_spec = raw_gate_non_spec[:, num_decode_tokens:]
                    beta_non_spec = beta_non_spec[:, num_decode_tokens:]

                assert attn_metadata.prefill_state_indices is not None
                assert attn_metadata.prefill_has_initial_state is not None
                prefill_meta = attn_metadata.non_spec_prefill_metadata
                assert prefill_meta is not None
                core_prefill = self._run_prefill(
                    q_non_spec,
                    k_non_spec,
                    v_non_spec,
                    raw_gate_non_spec,
                    beta_non_spec,
                    recurrent_state,
                    attn_metadata.prefill_state_indices,
                    attn_metadata.prefill_has_initial_state,
                    prefill_meta.chunk,
                )
                core_non_spec = (
                    torch.cat((core_decode, core_prefill), dim=1) if core_decode is not None else core_prefill
                )
            elif attn_metadata.num_decodes > 0:
                assert attn_metadata.non_spec_query_start_loc is not None
                assert attn_metadata.non_spec_state_indices_tensor is not None
                core_non_spec = self._run_recurrent(
                    q_non_spec,
                    k_non_spec,
                    v_non_spec,
                    raw_gate_non_spec,
                    beta_non_spec,
                    recurrent_state,
                    attn_metadata.non_spec_query_start_loc[: attn_metadata.num_decodes + 1],
                    attn_metadata.non_spec_state_indices_tensor,
                )

        if core_spec is None and core_non_spec is None:
            # Idle DP dummy runs carry graph-shaped metadata with no live work.
            # Do not feed a previous replay's output through the norm gate.
            core_attn_out.zero_()
            if native_prefill_metadata is None:
                maybe_save_kv_layer_to_connector("", [])
            return

        norm_out = core_attn_out[:, :num_actual_tokens]
        single_core = core_spec if core_non_spec is None else core_non_spec if core_spec is None else None
        if (
            single_core is not None
            and single_core.shape == norm_out.shape
            and single_core.dtype == norm_out.dtype
            and single_core.device == norm_out.device
            and single_core.is_contiguous()
        ):
            # A single full-coverage branch is already in destination order.
            # Read it directly; clearing/copying the destination would be wasted.
            norm_input = single_core
        else:
            # FULL graphs can leave holes in mixed index sets. Preserve both
            # zero-input norm semantics and the original copy/cast ordering.
            norm_out.zero_()
            if core_spec is not None and core_non_spec is not None:
                assert spec_token_indices is not None
                assert non_spec_token_indices is not None
                assert spec_token_indices.numel() + non_spec_token_indices.numel() <= num_actual_tokens
                norm_out.index_copy_(1, spec_token_indices, core_spec)
                norm_out.index_copy_(1, non_spec_token_indices, core_non_spec)
            elif core_spec is not None:
                norm_out.copy_(core_spec)
            else:
                norm_out.copy_(core_non_spec)
            norm_input = norm_out

        return norm_input
