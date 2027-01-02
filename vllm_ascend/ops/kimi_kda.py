# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend Kimi K3 delta attention with TP x PCP head-sharded state."""

from os import getenv

import torch
import torch_npu
from einops import rearrange
from fla_npu.ops.ascendc import causal_conv1d_fn, causal_conv1d_update
try:
    from fla_npu.ops.ascendc import npu_mega_recurrent_kda
except ImportError:
    npu_mega_recurrent_kda = None
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import divide, tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig
from vllm.model_executor.utils import refill_derived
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
from vllm_ascend.attention.gdn_attn_builder import AscendGDNHostMetadataBackend, AscendGDNHostMetadataBuilder
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.parallel_state import get_gproj_tp_group, get_qkv_iproj_tp_group
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.models.glm5next.kda_input_projection_tp import KDAInputProjectionTPLayout
from vllm_ascend.ops.head_parallel import (
    HeadParallelColumnLinear,
    HeadParallelMergedColumnLinear,
    HeadParallelRowLinear,
    get_head_parallel_rank,
    get_head_parallel_size,
    get_projection_parallel_size,
    load_head_shard,
)
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda
from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords
from vllm_ascend.ops.linear_op import OProjRowParallelOp
from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import (
    AscendW4A8MXFPDynamicLinearMethod,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicLinearMethod,
)
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.utils import npu_stream_switch

if HAS_TILELANG:
    from vllm_ascend.ops.tilelang.kimi.kda_recoverssm import kda_recoverssm_verify
else:
    from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify


_PACKED_CONV_MODEL_SHAPE = (96, 128, 4)  # Number of heads, head dimension, convolution window.
_PACKED_CONV_LOCAL_TP_SIZES = (8, 16)
_F_PROJ_SHARD_ID = 1
_KDA_BFG_STREAM: torch.npu.Stream | None = None
_MEGA_KDA_SUPPORTED_HEADS = (6, 12, 96)
_MEGA_KDA_MAX_TOKENS = 384


def _kda_bfg_stream() -> torch.npu.Stream:
    """Share one persistent auxiliary stream across KDA layers."""
    global _KDA_BFG_STREAM
    if _KDA_BFG_STREAM is None:
        _KDA_BFG_STREAM = torch_npu.npu.Stream()
    return _KDA_BFG_STREAM


def _pack_qkv_beta(qkv: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    profile = get_current_hardware_profile()
    if profile.supports(HardwareCapability.KIMI_DECODE_FUSED_OPS):
        beta_width = beta.shape[-1]
        if beta_width >= 12:
            fast_concat = getattr(torch.ops._C_ascend, "fast_concat_qkv_beta", None)
            if fast_concat is not None and qkv.shape[-1] + beta_width <= 7680:
                return fast_concat(qkv, beta)
    return torch.cat((qkv, beta), dim=-1)


class KimiKDAInputParallelLinear(_KimiGDNMergedColumnParallelLinear, HeadParallelMergedColumnLinear):
    def __init__(self, input_size: int, output_sizes: list[int], tp_size: int, **kwargs) -> None:
        parallel_size = get_projection_parallel_size()
        if tp_size != parallel_size:
            raise ValueError(f"Replicated shard TP size {tp_size} does not match projection group size {parallel_size}")
        super().__init__(input_size, output_sizes, replicated_shard_id=4, tp_size=tp_size, **kwargs)
        self.replicated_shard_ids = frozenset({self.replicated_shard_id})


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
    def _supports_block_table_update(self) -> bool:
        return type(self) is KimiKDAHostMetadataBuilder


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
    o_proj: RowParallelLinear
    recoverssm_records: AscendKDARecords | None

    # Worker startup prepares this layer after KV-cache binding.
    _requires_kda_state_copy = True
    use_contiguous_conv_indices = True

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
        self._use_rank_local_fused_norm = (
            uses_mixed_projection
            and self.pcp_size == 1
            and getattr(parallel_config, "tensor_parallel_size", 1) == 8
            and getattr(parallel_config, "decode_context_parallel_size", 1) == 8
            and self.head_dim == 128
            and self.local_num_heads == 12
        )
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
                # BF16 can round near-unit decay to one before replaying accepted tokens.
                verify_dtype=torch.float32,
            )
        self.uses_mixed_projection = uses_mixed_projection
        self._ascend_kda_state_copy = None
        self.qkv_layout: KDAInputProjectionTPLayout | None = None
        self._packed_conv_eligible = False
        fine_tp = getattr(vllm_config, "additional_config", {}).get("finegrained_tp_config", {})
        qkv_size = int(fine_tp.get("qkv_iproj_tensor_parallel_size", 1))
        gate_size = int(fine_tp.get("gproj_tensor_parallel_size", 1))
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
            o_proj = getattr(self.o_proj, "custom_op", None)
            self._local_tp_fused_norm_layout_supported = (
                isinstance(o_proj, OProjRowParallelOp)
                and self.head_dim == 128
                and 0 < self.gate_layout.heads <= 12
                and o_proj.input_is_parallel
                and o_proj.input_size_per_partition == self.gate_layout.width
            )
            # The packed weight is made contiguous in the model dtype at load time.
            self._packed_conv_eligible = (
                self.use_recoverssm
                and (self.num_heads, self.head_dim, self.conv_size) == _PACKED_CONV_MODEL_SHAPE
                and self.model_config.dtype == torch.bfloat16
                and self.num_spec + 1 in (4, 8)
                and get_ascend_device_type() == AscendDeviceType.A3
                and self.qkv_layout.size in _PACKED_CONV_LOCAL_TP_SIZES
            )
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
        # Upstream's FusedRMSNormGated constructor defaults to 1e-5, while
        # Kimi K3 checkpoints use the model-configured RMS epsilon (1e-6 for
        # the production checkpoint). Preserve the checkpoint contract used
        # by the validated v0.26 implementation.
        self.o_norm.eps = config.rms_norm_eps
        self.ascend_conv1d_weight: torch.Tensor | None = None
        self._mega_kda_requested = get_ascend_config().kimi_kda_decode_backend == "mega"
        self._mega_kda_ready = False
        self._mega_kda_op = None
        self._mega_qkv_weight: torch.Tensor | None = None
        self._mega_qkv_scale: torch.Tensor | None = None
        self._mega_qkv_scale_alg: int = 0
        self._mega_decay_a_weight: torch.Tensor | None = None
        self._mega_decay_b_weight: torch.Tensor | None = None
        self._mega_beta_weight: torch.Tensor | None = None
        self._mega_gate_weight: torch.Tensor | None = None
        self._mega_norm_weight: torch.Tensor | None = None
        self._mega_out_weight: torch.Tensor | None = None
        self._mega_a_log: torch.Tensor | None = None
        self._mega_dt_bias: torch.Tensor | None = None
        self._mega_replay_scratch: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._mega_accepted_ones: torch.Tensor | None = None
        self._mega_padded_indices: torch.Tensor | None = None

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
        load_head_shard(param, loaded_weight.reshape(-1), self.tp_rank)

    @torch.inference_mode()
    def process_weights_after_loading(self, act_dtype: torch.dtype | None = None) -> None:
        weight = self.conv1d.weight
        if weight.is_meta:
            return
        # The kernel reads [W, 3C]. Refill the captured storage on subsequent loads.
        dtype = act_dtype or self.model_config.dtype
        packed = weight.squeeze(1).T.to(dtype=dtype, memory_format=torch.contiguous_format, copy=True)
        refill_derived(self, "ascend_conv1d_weight", packed)
        self._prepare_mega_kda_weights(dtype)

    def _resolve_mega_kda_op(self):
        if not get_current_hardware_profile().supports(HardwareCapability.FLA_MEGA_RECURRENT_KDA):
            return None
        if npu_mega_recurrent_kda is None:
            raise RuntimeError(
                "kimi_kda_decode_backend='mega' requires fla_npu.ops.ascendc.npu_mega_recurrent_kda "
                "(install the Ascend 950 flash-linear-attention-npu wheel)."
            )
        return npu_mega_recurrent_kda

    @torch.inference_mode()
    def _prepare_mega_kda_weights(self, act_dtype: torch.dtype) -> None:
        """Prepare contiguous/NZ weight views once at load time so decode emits 0 glue ops."""
        self._mega_kda_ready = False
        self._mega_kda_op = None
        if (
            not self._mega_kda_requested
            or not self.uses_mixed_projection
            or self.qkv_layout is not None
            or self.hidden_size != 7168
            or self.head_dim != 128
            or self.conv_size != 4
            or self.local_num_heads not in _MEGA_KDA_SUPPORTED_HEADS
            or act_dtype != torch.bfloat16
        ):
            return
        mega_op = self._resolve_mega_kda_op()
        if mega_op is None:
            return
        if not hasattr(self, "fused_bfg_proj") or not hasattr(self.in_proj_qkvgfab, "weight"):
            return

        qkv_w = self.in_proj_qkvgfab.weight
        qkv_scale = getattr(self.in_proj_qkvgfab, "weight_scale", None)
        if qkv_w.dtype == torch.float8_e4m3fn:
            if qkv_scale is None:
                return
            # MXFP8 QKV kernel requires FRACTAL_NZ storage (format 29) and E8M0 scales.
            if qkv_w.device.type == "npu" and torch_npu.get_npu_format(qkv_w) != 29:
                return
            qkv_scale = qkv_scale.contiguous()
            if qkv_scale.dtype == torch.uint8:
                e8m0_dtype = getattr(torch, "float8_e8m0fnu", getattr(torch_npu, "float8_e8m0fnu", None))
                if e8m0_dtype is None:
                    return
                qkv_scale = qkv_scale.view(e8m0_dtype)
            inner_qm = getattr(self.in_proj_qkvgfab.quant_method, "quant_method", self.in_proj_qkvgfab.quant_method)
            scale_alg = int(getattr(inner_qm, "dynamic_mx_quant_scale_alg", 0))
        elif qkv_w.dtype == torch.bfloat16:
            qkv_scale = None
            scale_alg = 0
        else:
            return

        # MegaRecurrentKda requires BF16 [hidden_size, local_projection_size] output projection.
        n_heads = self.local_num_heads
        proj_dim = self.local_projection_size
        out_raw = getattr(self.o_proj, "weight", None)
        if out_raw is None or out_raw.dtype != torch.bfloat16 or out_raw.ndim != 2:
            return
        if out_raw.shape == (self.hidden_size, proj_dim):
            out_w = out_raw if out_raw.is_contiguous() else out_raw.contiguous()
        elif out_raw.shape == (proj_dim, self.hidden_size):
            out_w = out_raw.transpose(0, 1).contiguous()
        else:
            return

        bfg = self.fused_bfg_proj
        if bfg.weight.dtype != torch.bfloat16 or bfg.f_a_weight.dtype != torch.bfloat16 or bfg.f_b_weight.dtype != torch.bfloat16:
            return
        # _KDAFusedBFGLinear packs [beta (N), f_composed (N*D), gate (N*D)] along dim 0.
        # narrow() on dim 0 of a contiguous 2D tensor is zero-copy and remains contiguous.
        beta_view = bfg.weight.narrow(0, 0, n_heads)
        gate_view = bfg.weight.narrow(0, n_heads + proj_dim, proj_dim)

        self._mega_kda_op = mega_op
        self._mega_qkv_weight = qkv_w
        self._mega_qkv_scale = qkv_scale
        self._mega_qkv_scale_alg = scale_alg
        self._mega_decay_a_weight = bfg.f_a_weight if bfg.f_a_weight.is_contiguous() else bfg.f_a_weight.contiguous()
        self._mega_decay_b_weight = bfg.f_b_weight if bfg.f_b_weight.is_contiguous() else bfg.f_b_weight.contiguous()
        self._mega_beta_weight = beta_view if beta_view.is_contiguous() else beta_view.contiguous()
        self._mega_gate_weight = gate_view if gate_view.is_contiguous() else gate_view.contiguous()
        self._mega_out_weight = out_w
        refill_derived(self, "_mega_norm_weight", self.o_norm.weight.to(dtype=torch.float32).contiguous())
        refill_derived(self, "_mega_a_log", self.A_log.reshape(n_heads).to(dtype=torch.float32).contiguous())
        refill_derived(
            self,
            "_mega_dt_bias",
            self.dt_bias.reshape(n_heads, self.head_dim).to(dtype=torch.float32).contiguous(),
        )
        # Pre-allocate accepted-ones at max supported batch (1.5 KiB) so graph capture never emits torch.ones.
        refill_derived(
            self,
            "_mega_accepted_ones",
            torch.ones((_MEGA_KDA_MAX_TOKENS,), dtype=torch.int32, device=qkv_w.device),
        )
        # Pre-allocate -1-filled padded state_indices buffer (1.5 KiB) for zero-PadV3 SP decode.
        refill_derived(
            self,
            "_mega_padded_indices",
            torch.full((_MEGA_KDA_MAX_TOKENS,), -1, dtype=torch.int32, device=qkv_w.device),
        )
        self._mega_kda_ready = True

    def accepts_sp_padded_input(self, padded_tokens: int, actual_tokens: int) -> bool:
        """Return True when MegaKDA can consume SP-aligned rows directly, avoiding per-layer PadV3."""
        return (
            self._mega_kda_ready
            and not self.use_recoverssm
            and 0 < actual_tokens < padded_tokens <= 16
        )

    def _get_mega_replay_scratch(
        self, pool_slots: int, replay_cap: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lazily allocate static empty replay buffers once per layer (0 ZerosLike ops/step)."""
        cached = self._mega_replay_scratch
        if (
            cached is not None
            and cached[0] == pool_slots
            and cached[1].shape[2] >= replay_cap
            and cached[1].device == device
        ):
            if cached[1].shape[2] == replay_cap:
                return cached[1], cached[2], cached[3]
            return (
                cached[1][:, :, :replay_cap, :],
                cached[2][:, :, :replay_cap, :],
                cached[3][:, :, :replay_cap, :],
            )
        n_heads = self.local_num_heads
        head_dim = self.head_dim
        replay_u = torch.empty((pool_slots, n_heads, replay_cap, head_dim), dtype=torch.float32, device=device)
        replay_k = torch.empty((pool_slots, n_heads, replay_cap, head_dim), dtype=torch.float16, device=device)
        replay_decay = torch.empty((pool_slots, n_heads, replay_cap, head_dim), dtype=torch.float32, device=device)
        self._mega_replay_scratch = (pool_slots, replay_u, replay_k, replay_decay)
        return replay_u, replay_k, replay_decay

    def _try_forward_mega_kda(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Zero-glue fused MegaRecurrentKda fast path for decode/DCP on Ascend 950 (A5)."""
        if not self._mega_kda_ready or self._mega_kda_op is None or self.use_recoverssm:
            return None
        if hidden_states.ndim != 2 or hidden_states.dtype != torch.bfloat16:
            return None

        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        if not isinstance(attn_metadata_raw, dict):
            return None
        attn_metadata = attn_metadata_raw.get(self.prefix)
        if not isinstance(attn_metadata, GDNAttentionMetadata):
            return None

        if (
            attn_metadata.num_prefills > 0
            or attn_metadata.num_decodes <= 0
            or attn_metadata.spec_sequence_masks is not None
        ):
            return None
        num_actual_tokens = attn_metadata.num_actual_tokens
        num_decodes = attn_metadata.num_decodes
        if num_actual_tokens < 1 or num_actual_tokens > _MEGA_KDA_MAX_TOKENS or num_decodes > _MEGA_KDA_MAX_TOKENS:
            return None

        if self.kv_cache is None:
            return None
        conv_state, recurrent_state = self.kv_cache
        if conv_state is None or recurrent_state is None or conv_state.ndim != 3 or conv_state.shape[1] < 3:
            return None
        state_indices_raw = attn_metadata.non_spec_state_indices_tensor
        if state_indices_raw is None:
            return None

        wait_for_kv_layer_from_connector(self.prefix)

        state_indices = state_indices_raw[:num_decodes]
        if state_indices.ndim == 2:
            # Fast zero-copy path when inner dim == 1 (avoids 69 Contiguous kernels/step).
            state_indices = state_indices.reshape(-1) if state_indices.shape[1] == 1 else state_indices[:, 0]
        if state_indices.dtype != torch.int32 or not state_indices.is_contiguous():
            state_indices = state_indices.to(dtype=torch.int32).contiguous()

        pool_slots = conv_state.shape[0]
        replay_cap = max(1, conv_state.shape[1] - 2)
        replay_u, replay_k, replay_decay = self._get_mega_replay_scratch(pool_slots, replay_cap, hidden_states.device)
        if (
            self._mega_accepted_ones is None
            or self._mega_accepted_ones.shape[0] < num_decodes
            or self._mega_accepted_ones.device != hidden_states.device
        ):
            self._mega_accepted_ones = torch.ones((max(num_decodes, _MEGA_KDA_MAX_TOKENS),), dtype=torch.int32, device=hidden_states.device)
        accepted = self._mega_accepted_ones[:num_decodes]

        x_active = hidden_states[:num_actual_tokens]
        padded_rows = hidden_states.shape[0]
        if num_actual_tokens == num_decodes and num_decodes < padded_rows <= 16:
            # SP-padded BSH decode (e.g., B=1/2/4 on TP=8 -> padded_rows=8 within the same TileM=16):
            # pass -1 for inactive padding slots so MegaRecurrentKda skips state I/O, writes exact
            # 0.0 to tail rows, and eliminates per-layer PadV3 before sp_reduce_scatter.
            if state_indices_raw.shape[0] >= padded_rows and state_indices_raw.ndim == 1 and state_indices_raw.dtype == torch.int32 and state_indices_raw.is_contiguous():
                mega_indices = state_indices_raw[:padded_rows]
            else:
                if (
                    self._mega_padded_indices is None
                    or self._mega_padded_indices.shape[0] < padded_rows
                    or self._mega_padded_indices.device != hidden_states.device
                ):
                    self._mega_padded_indices = torch.full(
                        (_MEGA_KDA_MAX_TOKENS,), -1, dtype=torch.int32, device=hidden_states.device
                    )
                mega_indices = self._mega_padded_indices[:padded_rows]
                mega_indices[:num_decodes].copy_(state_indices)
                mega_indices[num_decodes:padded_rows].fill_(-1)
            mega_accepted = self._mega_accepted_ones[:padded_rows]
            out_padded, _, _, _, _ = self._mega_kda_op(
                hidden_states=hidden_states.view(padded_rows, 1, self.hidden_size),
                qkv_projection_weight=self._mega_qkv_weight,
                decay_projection_a_weight=self._mega_decay_a_weight,
                decay_projection_b_weight=self._mega_decay_b_weight,
                beta_projection_weight=self._mega_beta_weight,
                output_gate_projection_weight=self._mega_gate_weight,
                output_norm_weight=self._mega_norm_weight,
                output_projection_weight=self._mega_out_weight,
                conv1d_weight=self.ascend_conv1d_weight,
                conv_state=conv_state,
                checkpoint_state=recurrent_state,
                replay_u=replay_u,
                replay_k=replay_k,
                replay_decay=replay_decay,
                state_indices=mega_indices,
                conv_num_accepted_tokens=mega_accepted,
                a_log=self._mega_a_log,
                dt_bias=self._mega_dt_bias,
                cu_seqlens=None,
                qkv_projection_weight_scale=self._mega_qkv_scale,
                qkv_scale_alg=self._mega_qkv_scale_alg,
                scale=self.head_dim**-0.5,
                lower_bound=self.gate_lower_bound if self.gate_lower_bound is not None else -5.0,
                rms_norm_eps=self.o_norm.eps,
            )
            maybe_save_kv_layer_to_connector("", [])
            out_2d = out_padded.view(padded_rows, self.hidden_size)
            if self.o_proj.tp_size > 1 and getattr(self.o_proj, "reduce_results", True):
                out_2d = tensor_model_parallel_all_reduce(out_2d)
            return out_2d

        if num_actual_tokens == num_decodes:
            # Pure S=1 decode -> 3D BSH path (0 Metadata kernels across all 69 layers).
            mega_in = x_active.view(num_decodes, 1, self.hidden_size)
            cu_seqlens = None
        else:
            # Variable-length / DCP decode -> 2D TH path (1 cached Metadata kernel across 69 layers).
            qsl = attn_metadata.non_spec_query_start_loc
            if qsl is None:
                return None
            mega_in = x_active
            cu_seqlens = qsl[: num_decodes + 1]

        out_active, _, _, _, _ = self._mega_kda_op(
            hidden_states=mega_in,
            qkv_projection_weight=self._mega_qkv_weight,
            decay_projection_a_weight=self._mega_decay_a_weight,
            decay_projection_b_weight=self._mega_decay_b_weight,
            beta_projection_weight=self._mega_beta_weight,
            output_gate_projection_weight=self._mega_gate_weight,
            output_norm_weight=self._mega_norm_weight,
            output_projection_weight=self._mega_out_weight,
            conv1d_weight=self.ascend_conv1d_weight,
            conv_state=conv_state,
            checkpoint_state=recurrent_state,
            replay_u=replay_u,
            replay_k=replay_k,
            replay_decay=replay_decay,
            state_indices=state_indices,
            conv_num_accepted_tokens=accepted,
            a_log=self._mega_a_log,
            dt_bias=self._mega_dt_bias,
            cu_seqlens=cu_seqlens,
            qkv_projection_weight_scale=self._mega_qkv_scale,
            qkv_scale_alg=self._mega_qkv_scale_alg,
            scale=self.head_dim**-0.5,
            lower_bound=self.gate_lower_bound if self.gate_lower_bound is not None else -5.0,
            rms_norm_eps=self.o_norm.eps,
        )
        maybe_save_kv_layer_to_connector("", [])

        out_2d = out_active.view(num_actual_tokens, self.hidden_size)
        if self.o_proj.tp_size > 1 and getattr(self.o_proj, "reduce_results", True):
            out_2d = tensor_model_parallel_all_reduce(out_2d)
        if num_actual_tokens == hidden_states.shape[0]:
            return out_2d
        out_full = hidden_states.new_zeros(hidden_states.shape)
        out_full[:num_actual_tokens].copy_(out_2d)
        return out_full

    def get_cache_checkpoint_alignment(self) -> int | None:
        # AscendC KDA scatters only the final recurrent state. The inherited
        # alignment describes upstream kernels that also export interior states.
        return None

    def get_attn_backend(self) -> type[AttentionBackend]:
        if self.use_recoverssm:
            return KimiKDARecoverSSMMetadataBackend
        return KimiKDAHostMetadataBackend

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        if self.qkv_layout is not None:
            return self._forward_local_tp(hidden_states)
        if self.pcp_size > 1:
            hidden_states = torch.ops.vllm.pcp_gather_tokens(hidden_states, self.pcp_size, self.prefix)
        mega_out = self._try_forward_mega_kda(hidden_states)
        if mega_out is not None:
            output = mega_out
        else:
            if hidden_states.shape[0] != positions.shape[0]:
                hidden_states = hidden_states[: positions.shape[0]]
            output = self._forward_projections(hidden_states, positions)
        if self.pcp_size > 1:
            output = torch.ops.vllm.pcp_scatter_tokens(output, self.pcp_size, self.prefix)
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

        gathered_ready = main.record_event()
        with npu_stream_switch(aux):
            aux.wait_event(gathered_ready)
            q_hidden.record_stream(aux)
            beta = self.b_proj(q_hidden)[0]
            beta_ready = aux.record_event()
        quantized = self._quantize_fused_qkv(q_hidden)
        # Overlap beta with input quantization, then serialize the two matmuls.
        main.wait_event(beta_ready)
        beta.record_stream(main)
        qkv = self._matmul_fused_qkv(quantized)

        gate_layout = self.gate_layout
        fused_norm = None
        if get_current_hardware_profile().supports(HardwareCapability.KIMI_DECODE_FUSED_OPS):
            fused_norm = getattr(torch.ops._C_ascend, "fused_transpose_gated_rmsnorm", None)
        o_proj = getattr(self.o_proj, "custom_op", None)
        use_fused_norm = (
            fused_norm is not None
            and self._local_tp_fused_norm_layout_supported
            and isinstance(o_proj, OProjRowParallelOp)
            and o_proj.tp_size == gate_layout.size
            and hidden.dtype == torch.bfloat16
            and self.o_norm.weight.dtype in (torch.float32, torch.bfloat16)
        )
        core_shape = (1, capacity, self.local_num_heads, self.head_dim)
        if use_fused_norm:
            # The fused kernel writes zero padding into the packed send buffer.
            core_out = hidden.new_empty(core_shape)
        else:
            core_out = hidden.new_zeros(core_shape)

        gate_hidden = owner
        if gate_layout.group is layout.group:
            gate_hidden = q_hidden
        elif gate_layout.group is not None:
            gate_hidden = gate_layout.group.all_gather(owner, dim=0)

        packed_qkv_beta = None
        received_for_conv = None
        received = None
        if layout.group is not None:
            if qkv.dtype != beta.dtype:
                raise RuntimeError("Kimi QKV/beta exchange requires equal raw projection dtypes.")
            packed_qkv_beta = _pack_qkv_beta(qkv, beta)
            if getenv("HCCL_OP_EXPANSION_MODE") not in ("AIV", "AIV_ONLY"):
                # Launch the exchange after packing so it can overlap G on main.
                qkv_beta_ready = main.record_event()
                with npu_stream_switch(aux):
                    aux.wait_event(qkv_beta_ready)
                    packed_qkv_beta.record_stream(aux)
                    received = layout.all_to_all(packed_qkv_beta)
        gate = self.g_proj(gate_hidden)[0]
        if gate_layout.group is not None:
            gate = gate.contiguous()
        if packed_qkv_beta is not None:
            if received is not None:
                main.wait_stream(aux)
                received.record_stream(main)
            else:
                # AIV and AIV_ONLY use the synchronous exchange on main.
                received = layout.all_to_all(packed_qkv_beta)
            if self._packed_conv_eligible and hasattr(torch.ops._C_ascend, "causal_conv1d_update_packed_qkv_beta"):
                received_for_conv = received.view(layout.size, capacity, 3 * layout.width + layout.heads)
            else:
                qkv, beta = layout.restore_qkv_beta(received, capacity)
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
            packed_qkv_beta=received_for_conv,
        )
        if gate_layout.group is not None:
            if received_gate is None:
                # An idle owner still owes its peers their gate shards.
                launch_gate_exchange()
            main.wait_stream(aux)
            assert received_gate is not None
            received_gate.record_stream(main)
        if use_fused_norm:
            assert fused_norm is not None and isinstance(o_proj, OProjRowParallelOp) and received_gate is not None
            rank_major_gate = received_gate.view(gate_layout.size, capacity, gate_layout.heads, gate_layout.head_dim)
            # Kimi KDA constructs its output norm with sigmoid gating.
            send_buf = fused_norm(
                norm_input.contiguous() if norm_input is not None else core_out,
                rank_major_gate,
                self.o_norm.weight,
                norm_input.shape[1] if norm_input is not None else 0,
                self.o_norm.eps,
            )
            if norm_input is not None:
                maybe_save_kv_layer_to_connector("", [])
            projected = o_proj.apply_from_send_buf(send_buf.view(-1), capacity)[0]
            return projected[: hidden.shape[0]]
        if norm_input is not None:
            assert received_gate is not None
            owner_gate = gate_layout.restore_gate(received_gate, capacity)
            self.o_norm.forward_oot(norm_input, owner_gate[: norm_input.shape[1]], out=core_out)
            maybe_save_kv_layer_to_connector("", [])
        projected = self.o_proj(core_out.reshape(capacity, -1))[0]
        return projected[: hidden.shape[0]]

    def _forward_projections(self, hidden_states: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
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
                beta_is_preprocessed=not self.use_recoverssm,
            )
            core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
            return self.o_proj(core_attn_out)[0]
        return super().forward(hidden_states, positions)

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
        if not self.use_recoverssm:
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
    ) -> None:
        """Dispatch speculative, prefill, and decode tokens through KDA kernels."""
        norm_input = self._forward_core(
            mixed_qkv,
            g1,
            beta,
            core_attn_out,
            beta_is_preprocessed=beta_is_preprocessed,
        )
        if norm_input is not None:
            if not (
                getattr(self, "_use_rank_local_fused_norm", False)
                and self._try_rank_local_fused_norm(norm_input, g2, core_attn_out)
            ):
                self.o_norm.forward_oot(norm_input, g2[: norm_input.shape[1]], out=core_attn_out)
            maybe_save_kv_layer_to_connector("", [])

    def _try_rank_local_fused_norm(self, norm_input: torch.Tensor, gate: torch.Tensor, output: torch.Tensor) -> bool:
        if not get_current_hardware_profile().supports(HardwareCapability.KIMI_DECODE_FUSED_OPS):
            return False
        fused_norm = getattr(torch.ops._C_ascend, "fused_transpose_gated_rmsnorm", None)
        if (
            fused_norm is None
            or not (norm_input.dtype == gate.dtype == torch.bfloat16)
            or self.o_norm.weight.dtype not in (torch.float32, torch.bfloat16)
        ):
            return False
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict) or attn_metadata[self.prefix].num_prefills:
            return False

        # One layout segment on this rank. Breakable graph replay requires
        # the caller's output allocation to keep the same address.
        norm_args = (
            norm_input,
            gate.unsqueeze(0),
            self.o_norm.weight,
            norm_input.shape[1],
            self.o_norm.eps,
        )
        fused_norm_out = getattr(fused_norm, "out", None)
        if fused_norm_out is not None and output.is_contiguous():
            fused_norm_out(*norm_args, False, output)
        else:
            output.copy_(fused_norm(*norm_args))
        return True

    def _forward_core(
        self, mixed_qkv, g1, beta, core_attn_out, *, beta_is_preprocessed=False, launch_gate=None, packed_qkv_beta=None
    ):
        """Original conv/spec/recurrent dispatch, with no dependency on output G."""
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        if attn_metadata_raw is None:
            core_attn_out.zero_()
            return

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata = attn_metadata_raw[self.prefix]
        assert isinstance(attn_metadata, GDNAttentionMetadata)

        # Layerwise KV pool hooks must stay inside this eager-break region:
        # the forward() caller may be traced, and these side effects (thread
        # locks, connector waits) would break the graph. Waiting here still
        # orders the deferred mamba state copy and the layer load before the
        # conv/recurrent kernels touch mamba state.
        wait_for_kv_layer_from_connector(self.prefix)

        num_actual_tokens = attn_metadata.num_actual_tokens
        use_recoverssm = self.use_recoverssm
        conv_state, recurrent_state = self.kv_cache
        if packed_qkv_beta is not None and num_actual_tokens > 0 and conv_state is None:
            raise RuntimeError(f"Missing KDA convolution state for active packed inputs in {self.prefix}.")
        conv_weights_t = self.ascend_conv1d_weight
        spec_masks = attn_metadata.spec_sequence_masks
        spec_token_indices = attn_metadata.spec_token_indx
        non_spec_token_indices = attn_metadata.non_spec_token_indx

        use_spec = (
            attn_metadata.num_spec_decodes > 0 and attn_metadata.spec_state_indices_tensor is not None
            if use_recoverssm
            else spec_masks is not None
        )
        spec_conv_meta = None
        if use_spec:
            spec_meta = attn_metadata.spec_decode_metadata
            assert spec_meta is not None
            spec_conv_meta = spec_meta.spec_causal_conv1d

        used_packed_conv = False
        if packed_qkv_beta is not None:
            assert self.qkv_layout is not None
            if (
                spec_conv_meta is not None
                and attn_metadata.num_prefills == 0
                and attn_metadata.num_decodes == 0
                and num_actual_tokens > 0
            ):
                max_query_len = self.num_spec + 1
                channels = 3 * self.qkv_layout.num_heads * self.qkv_layout.head_dim
                cache_indices = spec_conv_meta.cache_indices
                if cache_indices.ndim == 2:
                    cache_indices = cache_indices[:, 0]
                qsl = spec_conv_meta.query_start_loc
                accepted = spec_conv_meta.num_accepted_tokens
                if (
                    packed_qkv_beta.dtype == conv_state.dtype == torch.bfloat16
                    and conv_state.ndim == 3
                    and conv_state.shape[2] == channels
                    and conv_state.shape[1] >= max_query_len + 2
                    and conv_state.stride(2) == 1
                    and conv_state.stride(1) == channels
                    and conv_state.stride(0) % 16 == 0
                    and qsl.is_contiguous()
                    and accepted.is_contiguous()
                    and cache_indices.numel() >= qsl.numel() - 1
                    and accepted.numel() >= qsl.numel() - 1
                ):
                    mixed_qkv, beta = torch.ops._C_ascend.causal_conv1d_update_packed_qkv_beta(
                        packed_qkv_beta, conv_state, conv_weights_t, qsl, cache_indices, accepted, max_query_len
                    )
                    used_packed_conv = True
            if not used_packed_conv:
                mixed_qkv, beta = self.qkv_layout.restore_qkv_beta(packed_qkv_beta, packed_qkv_beta.shape[1])

        mixed_qkv = mixed_qkv[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        if use_recoverssm:
            beta = beta[:, :num_actual_tokens]
        else:
            beta = _prepare_beta(beta, num_actual_tokens, is_preprocessed=beta_is_preprocessed)

        if use_spec:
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
            assert spec_conv_meta is not None
            if not used_packed_conv:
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
