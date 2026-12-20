# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""[Role] Declare semantic profiles for supported Ascend hardware families.
[Invariants] Business code selects capabilities, not device-name strings.
[Timeouts & Locks] Immutable registration; no waits or locks.
[Side-Effect Policy] No device contexts or workloads are started here.

This module is the boundary between hardware identity and shared business
logic. Detection maps a SoC to one immutable :class:`HardwareProfile`; code
outside the device package then asks that profile about a semantic contract
instead of branching on an A2, A3, A5, or 310P name.

The profile uses three kinds of fields:

* A :class:`HardwareCapability` is a binary, independently testable contract
  that says a code path, operator ABI, runtime facility, or kernel variant is
  available. It describes the supported software-and-hardware stack, not just
  a physical instruction in the silicon. A caller must still check its model,
  shape, dtype, user configuration, and runtime preconditions.
* A ``*Policy`` or ``*Mode`` selects behavior or a default. It answers "which
  rule applies?", not "is the device capable?".
* A ``*Family`` selects one implementation from several equivalent interfaces.

The absence of a capability means that its consumer must use its documented
fallback or reject that feature. It does not, by itself, mean that every
related operation is unsupported on the device.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, auto
from types import MappingProxyType

from vllm_ascend.device.device_config import get_device_config
from vllm_ascend.device.hardware import AscendDeviceType

DCP_HEAD_SCATTER_SINGLE_ROW = 0
DCP_HEAD_SCATTER_MULTI_ROW = 1


class HardwareCapability(Enum):
    """Binary contracts consumed by shared business logic.

    ``profile.supports(X)`` answers only whether the exact contract documented
    for ``X`` is available. Capabilities are intentionally narrow so callers
    do not infer unrelated behavior from a device generation. New default or
    implementation-selection fields should normally be modeled as a policy,
    mode, or family rather than added here.

    A few historical members still describe a default or implementation
    selection. Their comments call this out explicitly; do not interpret them
    as broad claims about the underlying silicon.
    """

    # Legacy default: replace vLLM's custom-op list with ``["all"]`` during
    # platform configuration. Runtime extension loading is a separate contract.
    AUTO_ENABLE_CUSTOM_OPS = auto()
    # Register ATB extension entry points eagerly during worker construction.
    ATB_EXTENSIONS = auto()
    # Run the ATB matmul warmup that avoids first-request cache-write latency.
    ATB_WARMUP = auto()
    # Register fake/meta implementations for the custom BGMV and SGMV LoRA ops.
    BGMV_SGMV_META_REGISTRATION = auto()
    # SK scatter kernel for paged cache writes (A2/A3/A5 ABI).
    SCATTER_ND_CACHE_STORE = auto()
    # Extend SK cache writes to non-overlapping row-strided destinations.
    # A5 is excluded until arch35 handles their storage bounds correctly.
    SCATTER_ND_STRIDED_CACHE_STORE = auto()
    # Extend SK cache writes to FP8 E4M3FN/E5M2 (A5 ABI).
    SCATTER_ND_FP8_CACHE_STORE = auto()
    # Allow the CANN MegaMoe fused-MC2 path when its model, EP, and config checks pass.
    CANN_MEGAMOE = auto()
    # Allow A5 MegaMoe's MXFP-only path and its A5-specific calling conventions.
    CANN_MEGAMOE_MXFP = auto()
    # Allow the bundled Ascend DeepGEMM MegaMoE kernel for MXFP4 routed experts.
    DEEPGEMM_MEGA_MOE = auto()
    # Fuse the shared expert into the MegaMoe operator (enable_fused_mc2=3).
    # The capability states that the platform can run the shared expert inside
    # the operator; which weight/scale family that payload uses is a property of
    # the machine, taken from its routed MegaMoe contract: A5 keeps the MXFP
    # layouts (CANN_MEGAMOE_MXFP), A3 (arch22) uses the INT8 W8A8 layout. Both
    # assume the shared and routed experts share a residual width.
    CANN_MEGAMOE_SHARED_EXPERT_FUSION = auto()
    # Split a mixed chunked-prefill batch into separate prefill and decode FIA calls.
    CHUNKED_PREFILL_PHASE_SPLIT = auto()
    # CANN device-side FlashAttn metadata with strided paged GQA K/V.
    DEVICE_LENGTH_FLASH_ATTN = auto()
    # Optional flash_attn_npu_3 device-tiling ABI on A2/A3/A5.
    # Model eligibility is checked separately by the attention selector.
    FLASH_ATTN_NPU_3 = auto()
    # QFA INT8 paged attention (quant_flash_attn, quant_mode=12): the fused
    # INT8 GQA operator only ships kernels for the A2/A3 arches.
    QFA_INT8_PAGED_ATTENTION = auto()
    # Build CPU-affinity pools from the cluster-aware CPU topology.
    CLUSTER_CPU_TOPOLOGY = auto()
    # Legacy implementation selector: install the 310P-specific operator overrides.
    COMPATIBILITY_OP_IMPLEMENTATIONS = auto()
    # Install distributed-communication adaptations required by the compatibility path.
    DISTRIBUTED_COMMUNICATION_ADAPTATION = auto()
    # Use DSA C128-state kernel block sizes ``[4, 8, 16]`` instead of ``[8, 16, 32]``.
    DSA_C128_STATE_SMALL_BLOCK_SIZES = auto()
    # Use the DeepSeek-V4/DSA compressed-KV-cache layout and compressor/indexer flow.
    DSV4_COMPRESSED_CACHE = auto()
    # Use the DeepSeek-V4.1 mixed-quant cache and packaged QLI/QSMLA ABI.
    DSV41_PACKED_CACHE = auto()
    # Triton RMS/dot/gate/residual fusion for unrotated Engram inputs.
    ENGRAM_UNROTATED_GATE = auto()
    # Separate inverse-rotation MatMul followed by a chunked fused A3 gate.
    ENGRAM_ROTATED_GATE = auto()
    # Decode native FP8 codes and E8M0 group scales in Engram table lookups.
    ENGRAM_MXFP8 = auto()
    # Enable the DeepGEMM MegaMHC integration on supported devices.
    DEEPGEMM_MEGA_MHC = auto()
    # Route the DeepSeek-V4 mHC pre-mix through the delivered
    # ``mhc_pre_sinkhorn`` operator instead of the in-tree
    # ``npu_hc_pre_v2``/``npu_hc_pre_v3``.
    MHC_PRE_DELIVERED = auto()
    # --- A6 delivered-operator capabilities ---
    # CANN 9.3's ``cann_ops_transformer`` ships A6 (ascend960dt) kernels for
    # the DeepSeek-V4 fused ops below, and the A6 profile routes them through
    # ``vllm_ascend.device.dsa_cann_ops`` (or PTA for the hash-gating variant).
    # Other SoCs do not declare these contracts and keep the in-tree
    # ``torch.ops._C_ascend`` custom kernel (or their original PTA path).
    # SFA: BF16 sparse flash attention comes from the delivered package.
    SPARSE_FLASH_ATTENTION_DELIVERED = auto()
    # QSFA: quantized-KV sparse flash attention comes from the delivered package.
    KV_QUANT_SPARSE_FLASH_ATTENTION_DELIVERED = auto()
    # Partial RoPE in-place mul comes from the delivered package (its schema has
    # no ``negate_sin``; the shim folds the sign into the sine operand).
    INPLACE_PARTIAL_ROTARY_MUL_DELIVERED = auto()
    # DeepSeek-V4 compressor comes from the delivered package; its kernel stops
    # before RMSNorm + partial RoPE, which the shim applies after the call.
    COMPRESSOR_DELIVERED = auto()
    # Indexer quant+scatter uses the delivered ``cann_ops_transformer.indexer_quant_cache``
    # operator (4-D K cache + 4-D fp32 scale cache) instead of the in-tree
    # ``indexer_compress_epilog_v2`` custom op.
    INDEXER_QUANT_CACHE_DELIVERED = auto()
    # Route mHC post-mix through PTA ``torch_npu.npu_mhc_post`` instead of the
    # in-tree ``npu_hc_post`` custom op.
    MHC_POST_PTA = auto()
    # Hash-placement MoE gating (text-only rows) can use PTA
    # ``npu_moe_gating_top_k`` instead of the in-tree ``moe_gating_top_k_hash``.
    MOE_GATING_TOP_K_HASH_PTA = auto()
    # SwiGLU group-quant can use the ``cann_ops_nn`` delivered operator.
    # NOTE: kept OFF on A6 for now -- the delivered kernel segfaults inside
    # ``aclnnSwigluGroupQuantGetWorkspaceSize`` during GLM-5.3's profile forward.
    # The in-tree custom op stays in the A6 build list; the gated wiring in
    # ``cann_nn_ops`` is ready to re-enable once fixed in CANN.
    SWIGLU_GROUP_QUANT_DELIVERED = auto()
    # Node-local shared INT8 Engram tables can use the A3 Host VMM backend.
    ENGRAM_LOCAL_HOST_VMM = auto()
    # Enable dynamic-MX norm fusion and the associated ``wo_a`` weight-layout contract.
    DYNAMIC_MX_QUANT_FUSION = auto()
    # Select DynamicMxQuantV3 ``scale_alg=1`` for model paths that require it.
    DYNAMIC_MX_QUANT_SCALE_ALG_ONE = auto()
    # Allow GDN prefill to use the external FLA NPU fused operator.
    FLA_GDN_PREFILL = auto()
    # FLA recurrentGDN V2 can fuse Q/K L2 norm, gate and beta sigmoid.
    FLA_GDN_RECURRENT_FUSION = auto()
    # Hardware eligibility for A5 chunk32.
    FLA_GDN_PREFILL_CHUNK32 = auto()
    # Enable the FP8/C8 attention KV-cache ABI and matching attention preprocess paths.
    # This is not a general statement that every FP8 operation is supported.
    FP8_ATTENTION = auto()
    CROSS_DP_HBM_ENGRAM = auto()
    # Prepare and reuse the fixed CANN GBSA schedule across supported M3 decode layers.
    # Callers must also check block size, dtype, and uniform query length.
    MINIMAX_M3_GBSA_METADATA_REUSE = auto()
    # CANN GBSA INT8 full-quantization for MiniMax-M3 sparse attention.
    MINIMAX_M3_INT8_SPARSE_ATTENTION = auto()
    # Select the compatibility grouped-top-k router used by the fused-MoE path.
    FUSED_MOE_COMPATIBILITY = auto()
    # Use the single-kernel categorical sampler when its vocabulary bound passes.
    # TODO: A5 performance is pending validation because A5 hardware is unavailable;
    # add A5 performance results and enable this capability once hardware is available.
    FUSED_CATEGORICAL_SAMPLING = auto()
    # Use npu_rotary_mul with adjacent pairs (rotary_mode="interleave").
    FUSED_ROTARY_MUL_INTERLEAVE = auto()
    # Pass ``glu_alpha`` and ``glu_bias`` to the fused dequant-SwiGLU-quant operator.
    FUSED_SWIGLU_TUNING_ARGS = auto()
    # Select the compatibility GatedDeltaNet core and state-dtype implementation.
    GDN_COMPATIBILITY = auto()
    # Register the FX graph rewrite that fuses a supported matmul/reduce-scatter pattern.
    GRAPH_MM_REDUCE_SCATTER_FUSION = auto()
    # Register the FX graph rewrite that fuses the supported muls-plus-add pattern.
    GRAPH_MULS_ADD_FUSION = auto()
    # Out-of-place torch._foreach_add (aclnnForeachAddListV2). The in-place V1
    # form exists on every generation; only V2 is missing on A6.
    FOREACH_ADD_V2 = auto()
    # Register the FX graph rewrites for supported RMSNorm-plus-quant patterns.
    GRAPH_NORM_QUANT_FUSION = auto()
    # Register the FX graph rewrite that fuses q/k RMSNorm, RoPE and the weight-less
    # v RMSNorm into the SIMD ``split_qkv_rmsnorm_rope_vnorm`` Triton kernel.
    GRAPH_QKV_NORM_ROPE_FUSION = auto()
    # Let inplace_partial_rotary_mul negate sine internally; profiles without
    # this contract negate the sine input explicitly and pass negate_sin=False.
    INPLACE_PARTIAL_ROTARY_MUL_NEGATE_SIN = auto()
    # CANN FP8 indexer quantization plus separate page-strided K/scale writes.
    INDEXER_QUANT_CACHE = auto()
    # Prepare per-token INT8 KDA projection inputs before the BFG stream wait.
    KDA_INT8_QUANT_OVERLAP = auto()
    # ACLNN package includes the Kimi decode concat, gated RMSNorm and post-SFA gate.
    KIMI_DECODE_FUSED_OPS = auto()
    # GLM RecoverSSM can use the Triton chunked verification path.
    KDA_CHUNKED_VERIFY = auto()
    # Native sparse indexer ABI with INT8 Q/K, FP16 scales and FP32 scores.
    NATIVE_INT8_SPARSE = auto()
    # Reserve host CPUs for interrupt handling when constructing worker CPU pools.
    IRQ_CPU_RESERVATION = auto()
    # Create the local communication resource used by supported KV-transfer deployments.
    LOCAL_KV_COMM_RESOURCE = auto()
    # Cast packed FP4 weights to FRACTAL_NZ via a bare uint8 view so tiling does
    # not derive C0=32 from customize_dtype/input_dtype hints (rejected on A6).
    BARE_UINT8_FP4_NZ_CAST = auto()
    # Disable PTA op_early_start during device initialization when a chip's
    # runtime rejects or regresses with it enabled.
    DISABLE_OP_EARLY_START = auto()
    # Use vLLM-Ascend's custom BGMV/SGMV LoRA kernels when rank constraints also pass.
    LORA_CUSTOM_OPS = auto()
    # Use the token-fused MLA cache protocol for eligible FlashMLA models.
    MLA_FLASH = auto()
    # NoPE Prolog V3 with W8A8 projections and per-group INT8 KV.
    SFA_NOPE_PROLOG_V3 = auto()
    # Allow MLAPO with native floating-point projection weights, not only quantized weights.
    MLAPO_NATIVE_WEIGHTS = auto()
    # Accept ``fullmesh_v2`` as the MC2 communication algorithm.
    MC2_FULLMESH_V2_COMM = auto()
    # Accept hierarchical MC2 communication, subject to its expert-count constraints.
    MC2_HIERARCHY_COMM = auto()
    # Pass TP group/rank metadata required by the newer MoE dispatch/combine ABI.
    MOE_DISPATCH_EXTRA_ARGS = auto()
    # Pass shared-expert, expert-scale, quant-mode, and output-dtype metadata to MoE dispatch.
    MOE_DISPATCH_SHARED_EXPERT_ARGS = auto()
    # Route DeepSeek-V4 vision and hash rows through the fused
    # ``moe_gating_top_k_hash`` ABI with ``bias_vl`` and image sentinels.
    MOE_GATING_TOP_K_HASH_VISION = auto()
    # Allow the extended NPU graph backend; static-kernel mode depends on this contract.
    MM_REDUCE_SCATTER_AI_CPU_INFERENCE = auto()
    # Fuse an unquantized BF16 matmul with the TP ReduceScatter over AIV
    # communication, returning the SP token shard.
    MM_REDUCE_SCATTER_BF16 = auto()
    NPUGRAPH_EX = auto()
    # Use ``torch_npu.npu_top_k_top_p`` for sampling instead of pytorch fallback.
    NPU_TOP_K_TOP_P = auto()
    # Allow shared paged-attention decode when graph mode, shape, and model checks pass.
    PAGED_ATTENTION = auto()
    # Use eight-row Qwen4Exp HC gate-mix tiles for large prefill batches.
    # A2, A3, and A5 validated parity and a performance benefit at the
    # family-specific dispatch threshold; other profiles retain one-row dispatch.
    QWEN4EXP_HC_GATE_MIX_ROW_BLOCK = auto()
    # Inspect PCIe topology to distinguish 310P Root-Complex and endpoint deployments.
    RC_DEVICE_DISCOVERY = auto()
    # Fused RMSNorm+cast is available for the A2/A3 (CANN 9.1) path.
    RMS_NORM_CAST = auto()
    # Fused RMSNorm and dynamic per-token INT8 quantization on A3.
    RMS_NORM_DYNAMIC_QUANT = auto()
    # Import and register the compiled vLLM-Ascend custom-op library at runtime.
    # This is independent of whether custom ops are enabled by default.
    RUNTIME_CUSTOM_OPS = auto()
    # The fused add+RMSNorm+bias custom op needs aclnnAddRmsNormBias, which
    # CANN does not provide for A6 (no libopapi symbol, no ascend960dt kernel).
    ADD_RMS_NORM_BIAS_OP = auto()
    # Legacy implementation selector: install the standard worker patch bundle.
    STANDARD_WORKER_PATCHES = auto()
    # Legacy implementation selector: install the standard Mamba platform patch.
    STANDARD_MAMBA_PATCH = auto()
    # Reserved contract for the A5 SwiGLU OAI MX-quant path; it currently has no consumer.
    SWIGLU_OAI_MX_QUANT = auto()
    # Hardware support for TileLang kernels. Check package availability separately.
    SUPPORT_TILELANG = auto()
    # Use the Triton batch-memcpy kernel for Mamba state copies.
    TRITON_BATCH_MEMCPY = auto()
    # Native TurboQuant 4-bit non-causal MLA cache and SFA kernels.
    TURBOQUANT_4BIT_NC_CACHE = auto()
    # Honor MLAPO enablement on any pipeline role; other profiles limit it to decode consumers.
    UNRESTRICTED_MLAPO = auto()
    # The device OPP provides the A8W4 GroupedMatmulSituQuantMsd operator.
    GMM1_SITU_QUANT_MSD = auto()
    # Enable the custom QSFA route for GLM DSA packed INT8 attention.
    GLM_DSA_PACKED_INT8_QSFA = auto()


class WeightFormat(Enum):
    """Data formats a SoC can execute in its matmul units.

    ``FP8`` names the OCP 8-bit floating point family the way checkpoints
    declare it (``quant_method: fp8``), covering both E4M3 and E5M2 instead of
    pinning one element dtype; Ascend's own ``hifloat8`` is a different numeric
    format and keeps its own ``HIF8`` member so callers never have to guess
    which one a device means. The MX members keep their OCP names because they
    name a format *and* a scale scheme: ``MXFP8`` is ``FP8`` with one ``E8M0``
    scale per 32 elements, and ``MXFP4`` is the FP4 E2M1 element format with the
    same scaling. ``INT4`` covers the integer 4-bit matmul that both ``W4A8``
    (int4 weights, int8 activations) and ``W4A4`` (int4 weights and activations)
    build on; it is not interchangeable with the block-scaled ``MXFP4``.

    Format support is a property of the silicon, not of the checkpoint: A5 adds
    FP8 and the block-scaled MX variants on top of the formats every generation
    has, so business logic that picks an execution path must ask for the format
    instead of inferring it from the device identity.
    """

    BF16 = auto()
    FP16 = auto()
    INT8 = auto()
    INT4 = auto()
    FP8 = auto()
    HIF8 = auto()
    MXFP8 = auto()
    MXFP4 = auto()


class AttentionBackendFamily(Enum):
    """Attention backend implementation families selected by the platform."""

    STANDARD = auto()
    COMPATIBILITY = auto()


class FlashAttentionNpu3Model(Enum):
    """Model families eligible for the optional flash-attention-npu backend.

    Model architectures and runtime configuration are checked by the selector.
    """

    MINIMAX = auto()
    STEP5 = auto()
    QWEN = auto()
    QWEN3 = auto()


class CPUBindingMode(Enum):
    """CPU binding policies selected for worker processes."""

    TOPO_AFFINITY = "topo_affinity"
    GLOBAL_SLICE = "global_slice"


class DeviceAdaptorFamily(Enum):
    """Device operation adaptor implementation families."""

    STANDARD = auto()
    FP8_OPTIMIZED = auto()
    COMPATIBILITY = auto()
    A6 = auto()


class DeviceAddressingMode(Enum):
    """PCIe device addressing policies used by CPU binding."""

    DIRECT = auto()
    DUAL_CHIP_CARD = auto()


class MoECommPolicy(Enum):
    """MoE communication selection policies."""

    CAPACITY_AND_EXPERT_DENSITY = auto()
    FUSED_OR_CAPACITY = auto()
    CAPACITY_AND_WORLD_SIZE = auto()
    ALLGATHER = auto()


class QuantizationBackendFamily(Enum):
    """Quantization configuration implementation families."""

    STANDARD = auto()
    COMPATIBILITY = auto()


class WeightLayoutPolicy(Enum):
    """Weight layout selection policies for supported hardware families."""

    CONFIGURABLE = auto()
    FORCE_NZ = auto()


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Immutable semantic contracts registered for one SoC family.

    ``_device_type`` is registration metadata and must not escape into business
    logic. Family, mode, and policy fields select implementations or behavior;
    ``capabilities`` records additive binary support contracts.
    """

    # Identity is private to detection and profile registration.
    _device_type: AscendDeviceType
    # Mutually exclusive implementation and behavior selections.
    attention_backend_family: AttentionBackendFamily
    cpu_binding_mode: CPUBindingMode
    default_worker_cls: str
    device_adaptor_family: DeviceAdaptorFamily
    device_addressing_mode: DeviceAddressingMode
    weight_layout_policy: WeightLayoutPolicy
    moe_comm_policy: MoECommPolicy
    quantization_backend_family: QuantizationBackendFamily
    native_weight_formats: frozenset[WeightFormat]
    # Independent, additive contracts queried with ``supports``.
    capabilities: frozenset[HardwareCapability]

    # Operator availability alone does not determine which model route to use.
    flash_attn_npu_3_models: frozenset[FlashAttentionNpu3Model] = frozenset()

    # A5 streams rank contributions across eight output rows per tile.
    dcp_head_scatter_mode: int = DCP_HEAD_SCATTER_SINGLE_ROW

    # NZ mm/addmm is supported, but batched matmul rejects NZ weights.
    requires_2d_nz_linear_input: bool = False
    # The MemCache KV pool must own its capacity in a separate LocalService.
    memcache_requires_standalone: bool = False
    # A5 uses mixed softmax for compatibility with CANN GBSA packages that
    # reject BF16 precision 0. A3 retains FP32 online softmax.
    minimax_m3_gbsa_bf16_softmax_precision: int = 0
    # Fixed GDN verification uses the strided recurrent kernel at/above this
    # query length to work around native operator numerical failures. None
    # retains native dispatch; this is a stack workaround, not a silicon limit.
    gdn_fixed_spec_recurrent_fallback_min_query_len: int | None = None
    # First row count where the integrated Qwen4Exp HC gate-mix wrapper is
    # faster than the one-row kernel on this hardware family.
    qwen4exp_hc_gate_mix_row_block_min_rows: int = 2048
    # Number of int32 elements the packaged SparseFlashMla metadata operator
    # accepts. The value is fixed by the delivered operator ABI, not the model.
    smla_metadata_size: int = 1024

    def supports(self, capability: HardwareCapability) -> bool:
        """Return whether the exact documented ``capability`` contract is available."""

        return capability in self.capabilities

    def supports_weight_format(self, weight_format: WeightFormat) -> bool:
        """Return whether this hardware family can execute ``weight_format``."""

        return weight_format in self.native_weight_formats


_STANDARD_WEIGHT_FORMATS = frozenset(
    {
        WeightFormat.BF16,
        WeightFormat.FP16,
        WeightFormat.INT8,
    }
)
# A2/A3/A5 run int4 weights through the W4A8 quantized matmul; 310P only ships
# INT8 quantized kernels.
_INT4_WEIGHT_FORMATS = _STANDARD_WEIGHT_FORMATS | {WeightFormat.INT4}
# A5 adds the FP8 and block-scaled MX formats on top of the int4 set.
_FP8_WEIGHT_FORMATS = _INT4_WEIGHT_FORMATS | {
    WeightFormat.FP8,
    WeightFormat.HIF8,
    WeightFormat.MXFP8,
    WeightFormat.MXFP4,
}


_STANDARD_CAPABILITIES = frozenset(
    {
        HardwareCapability.AUTO_ENABLE_CUSTOM_OPS,
        HardwareCapability.ATB_EXTENSIONS,
        HardwareCapability.ATB_WARMUP,
        HardwareCapability.ADD_RMS_NORM_BIAS_OP,
        HardwareCapability.BGMV_SGMV_META_REGISTRATION,
        HardwareCapability.FLA_GDN_PREFILL,
        HardwareCapability.FLA_GDN_RECURRENT_FUSION,
        HardwareCapability.FUSED_ROTARY_MUL_INTERLEAVE,
        HardwareCapability.FUSED_SWIGLU_TUNING_ARGS,
        HardwareCapability.GRAPH_MM_REDUCE_SCATTER_FUSION,
        HardwareCapability.GRAPH_MULS_ADD_FUSION,
        HardwareCapability.FOREACH_ADD_V2,
        HardwareCapability.GRAPH_NORM_QUANT_FUSION,
        HardwareCapability.GRAPH_QKV_NORM_ROPE_FUSION,
        HardwareCapability.INPLACE_PARTIAL_ROTARY_MUL_NEGATE_SIN,
        HardwareCapability.IRQ_CPU_RESERVATION,
        HardwareCapability.LORA_CUSTOM_OPS,
        HardwareCapability.MC2_HIERARCHY_COMM,
        HardwareCapability.MOE_GATING_TOP_K_HASH_VISION,
        HardwareCapability.NPUGRAPH_EX,
        HardwareCapability.PAGED_ATTENTION,
        HardwareCapability.RUNTIME_CUSTOM_OPS,
        HardwareCapability.SFA_NOPE_PROLOG_V3,
        HardwareCapability.SCATTER_ND_CACHE_STORE,
        HardwareCapability.SCATTER_ND_STRIDED_CACHE_STORE,
        HardwareCapability.STANDARD_MAMBA_PATCH,
        HardwareCapability.STANDARD_WORKER_PATCHES,
        HardwareCapability.TRITON_BATCH_MEMCPY,
        HardwareCapability.TURBOQUANT_4BIT_NC_CACHE,
    }
)
_A3_CAPABILITIES = _STANDARD_CAPABILITIES | {
    HardwareCapability.GMM1_SITU_QUANT_MSD,
    HardwareCapability.ENGRAM_LOCAL_HOST_VMM,
    HardwareCapability.KDA_INT8_QUANT_OVERLAP,
    HardwareCapability.KDA_CHUNKED_VERIFY,
    HardwareCapability.NATIVE_INT8_SPARSE,
    HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE,
    HardwareCapability.ENGRAM_ROTATED_GATE,
    HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION,
    HardwareCapability.RMS_NORM_DYNAMIC_QUANT,
    HardwareCapability.MC2_FULLMESH_V2_COMM,
    HardwareCapability.MM_REDUCE_SCATTER_BF16,
    HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK,
    HardwareCapability.RMS_NORM_CAST,
}
_DEFAULT_WORKER_CLS = "vllm_ascend.worker.worker.NPUWorker"
_HARDWARE_PROFILES: Mapping[AscendDeviceType, HardwareProfile] = MappingProxyType(
    {
        AscendDeviceType.A2: HardwareProfile(
            _device_type=AscendDeviceType.A2,
            flash_attn_npu_3_models=frozenset({FlashAttentionNpu3Model.MINIMAX, FlashAttentionNpu3Model.QWEN}),
            attention_backend_family=AttentionBackendFamily.STANDARD,
            cpu_binding_mode=CPUBindingMode.TOPO_AFFINITY,
            default_worker_cls=_DEFAULT_WORKER_CLS,
            device_adaptor_family=DeviceAdaptorFamily.STANDARD,
            device_addressing_mode=DeviceAddressingMode.DIRECT,
            weight_layout_policy=WeightLayoutPolicy.CONFIGURABLE,
            moe_comm_policy=MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY,
            quantization_backend_family=QuantizationBackendFamily.STANDARD,
            native_weight_formats=_INT4_WEIGHT_FORMATS,
            capabilities=_STANDARD_CAPABILITIES
            | {
                HardwareCapability.FLASH_ATTN_NPU_3,
                HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE,
                HardwareCapability.MINIMAX_M3_INT8_SPARSE_ATTENTION,
                HardwareCapability.FUSED_CATEGORICAL_SAMPLING,
                HardwareCapability.MM_REDUCE_SCATTER_BF16,
                HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK,
                HardwareCapability.RMS_NORM_CAST,
                HardwareCapability.NPU_TOP_K_TOP_P,
                HardwareCapability.QFA_INT8_PAGED_ATTENTION,
                # Atlas A2 provides the CANN MegaMoe operator for the INT
                # quant paths (arch22 kernel, e.g.
                # mega_moe_kernel_a2_bf16_w4a8.hpp). CANN_MEGAMOE_MXFP is
                # deliberately not granted: that capability also changes
                # x_active_mask handling to a convention the A2 operator does
                # not implement.
                HardwareCapability.CANN_MEGAMOE,
                HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION,
            },
        ),
        AscendDeviceType.A3: HardwareProfile(
            _device_type=AscendDeviceType.A3,
            flash_attn_npu_3_models=frozenset(
                {FlashAttentionNpu3Model.MINIMAX, FlashAttentionNpu3Model.QWEN, FlashAttentionNpu3Model.QWEN3}
            ),
            attention_backend_family=AttentionBackendFamily.STANDARD,
            cpu_binding_mode=CPUBindingMode.GLOBAL_SLICE,
            default_worker_cls=_DEFAULT_WORKER_CLS,
            device_adaptor_family=DeviceAdaptorFamily.STANDARD,
            device_addressing_mode=DeviceAddressingMode.DUAL_CHIP_CARD,
            weight_layout_policy=WeightLayoutPolicy.CONFIGURABLE,
            moe_comm_policy=MoECommPolicy.FUSED_OR_CAPACITY,
            memcache_requires_standalone=True,
            quantization_backend_family=QuantizationBackendFamily.STANDARD,
            native_weight_formats=_INT4_WEIGHT_FORMATS,
            capabilities=_A3_CAPABILITIES
            | {
                HardwareCapability.KIMI_DECODE_FUSED_OPS,
                HardwareCapability.CANN_MEGAMOE,
                HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION,
                HardwareCapability.FLASH_ATTN_NPU_3,
                HardwareCapability.GLM_DSA_PACKED_INT8_QSFA,
                HardwareCapability.FUSED_CATEGORICAL_SAMPLING,
                HardwareCapability.MOE_DISPATCH_EXTRA_ARGS,
                HardwareCapability.NPU_TOP_K_TOP_P,
                HardwareCapability.QFA_INT8_PAGED_ATTENTION,
            },
        ),
        AscendDeviceType._310P: HardwareProfile(
            _device_type=AscendDeviceType._310P,
            attention_backend_family=AttentionBackendFamily.COMPATIBILITY,
            cpu_binding_mode=CPUBindingMode.TOPO_AFFINITY,
            default_worker_cls="vllm_ascend._310p.worker_310p.NPUWorker310",
            device_adaptor_family=DeviceAdaptorFamily.COMPATIBILITY,
            device_addressing_mode=DeviceAddressingMode.DIRECT,
            weight_layout_policy=WeightLayoutPolicy.FORCE_NZ,
            moe_comm_policy=MoECommPolicy.ALLGATHER,
            quantization_backend_family=QuantizationBackendFamily.COMPATIBILITY,
            native_weight_formats=_STANDARD_WEIGHT_FORMATS,
            capabilities=frozenset(
                {
                    HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS,
                    HardwareCapability.DISTRIBUTED_COMMUNICATION_ADAPTATION,
                    HardwareCapability.FUSED_MOE_COMPATIBILITY,
                    HardwareCapability.FUSED_SWIGLU_TUNING_ARGS,
                    HardwareCapability.GDN_COMPATIBILITY,
                    HardwareCapability.IRQ_CPU_RESERVATION,
                    HardwareCapability.LORA_CUSTOM_OPS,
                    HardwareCapability.NPU_TOP_K_TOP_P,
                    HardwareCapability.RC_DEVICE_DISCOVERY,
                    HardwareCapability.RUNTIME_CUSTOM_OPS,
                }
            ),
        ),
        AscendDeviceType.A5: HardwareProfile(
            _device_type=AscendDeviceType.A5,
            # A5 uses CANN flash_attn by default. Step5 temporarily uses the
            # ecosystem FA3 operator because CANN flash_attn does not support it.
            # TODO: Route Step5 back to CANN flash_attn and remove this exception
            # once CANN supports Step5 and the integration is validated.
            flash_attn_npu_3_models=frozenset({FlashAttentionNpu3Model.STEP5}),
            qwen4exp_hc_gate_mix_row_block_min_rows=1024,
            dcp_head_scatter_mode=DCP_HEAD_SCATTER_MULTI_ROW,
            requires_2d_nz_linear_input=True,
            minimax_m3_gbsa_bf16_softmax_precision=1,
            attention_backend_family=AttentionBackendFamily.STANDARD,
            cpu_binding_mode=CPUBindingMode.TOPO_AFFINITY,
            default_worker_cls=_DEFAULT_WORKER_CLS,
            device_adaptor_family=DeviceAdaptorFamily.FP8_OPTIMIZED,
            device_addressing_mode=DeviceAddressingMode.DIRECT,
            weight_layout_policy=WeightLayoutPolicy.CONFIGURABLE,
            moe_comm_policy=MoECommPolicy.CAPACITY_AND_WORLD_SIZE,
            quantization_backend_family=QuantizationBackendFamily.STANDARD,
            native_weight_formats=_FP8_WEIGHT_FORMATS,
            capabilities=frozenset(
                {
                    HardwareCapability.AUTO_ENABLE_CUSTOM_OPS,
                    HardwareCapability.SCATTER_ND_CACHE_STORE,
                    HardwareCapability.SCATTER_ND_FP8_CACHE_STORE,
                    HardwareCapability.CANN_MEGAMOE,
                    HardwareCapability.CANN_MEGAMOE_MXFP,
                    HardwareCapability.DEEPGEMM_MEGA_MOE,
                    HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION,
                    HardwareCapability.DEVICE_LENGTH_FLASH_ATTN,
                    HardwareCapability.FLASH_ATTN_NPU_3,
                    HardwareCapability.CHUNKED_PREFILL_PHASE_SPLIT,
                    HardwareCapability.CLUSTER_CPU_TOPOLOGY,
                    HardwareCapability.DSA_C128_STATE_SMALL_BLOCK_SIZES,
                    HardwareCapability.DSV4_COMPRESSED_CACHE,
                    HardwareCapability.DSV41_PACKED_CACHE,
                    HardwareCapability.ENGRAM_UNROTATED_GATE,
                    HardwareCapability.ENGRAM_MXFP8,
                    HardwareCapability.DEEPGEMM_MEGA_MHC,
                    HardwareCapability.KIMI_DECODE_FUSED_OPS,
                    HardwareCapability.DYNAMIC_MX_QUANT_FUSION,
                    HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE,
                    HardwareCapability.FLA_GDN_PREFILL,
                    HardwareCapability.FLA_GDN_RECURRENT_FUSION,
                    HardwareCapability.FLA_GDN_PREFILL_CHUNK32,
                    HardwareCapability.FP8_ATTENTION,
                    HardwareCapability.CROSS_DP_HBM_ENGRAM,
                    HardwareCapability.INDEXER_QUANT_CACHE,
                    HardwareCapability.FUSED_ROTARY_MUL_INTERLEAVE,
                    HardwareCapability.GRAPH_MM_REDUCE_SCATTER_FUSION,
                    HardwareCapability.GRAPH_MULS_ADD_FUSION,
                    HardwareCapability.FOREACH_ADD_V2,
                    HardwareCapability.GRAPH_NORM_QUANT_FUSION,
                    HardwareCapability.LOCAL_KV_COMM_RESOURCE,
                    HardwareCapability.LORA_CUSTOM_OPS,
                    HardwareCapability.MC2_HIERARCHY_COMM,
                    HardwareCapability.MLA_FLASH,
                    HardwareCapability.MLAPO_NATIVE_WEIGHTS,
                    HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE,
                    HardwareCapability.MOE_DISPATCH_EXTRA_ARGS,
                    HardwareCapability.MOE_DISPATCH_SHARED_EXPERT_ARGS,
                    HardwareCapability.MM_REDUCE_SCATTER_AI_CPU_INFERENCE,
                    HardwareCapability.MM_REDUCE_SCATTER_BF16,
                    HardwareCapability.MOE_GATING_TOP_K_HASH_VISION,
                    HardwareCapability.NPUGRAPH_EX,
                    HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK,
                    HardwareCapability.RUNTIME_CUSTOM_OPS,
                    HardwareCapability.STANDARD_MAMBA_PATCH,
                    HardwareCapability.STANDARD_WORKER_PATCHES,
                    HardwareCapability.SWIGLU_OAI_MX_QUANT,
                    HardwareCapability.SUPPORT_TILELANG,
                    HardwareCapability.TRITON_BATCH_MEMCPY,
                    HardwareCapability.UNRESTRICTED_MLAPO,
                    HardwareCapability.NPU_TOP_K_TOP_P,
                    HardwareCapability.ADD_RMS_NORM_BIAS_OP,
                }
            ),
        ),
        AscendDeviceType.A6: HardwareProfile(
            _device_type=AscendDeviceType.A6,
            # CANN 9.3's packaged SparseFlashMla metadata rejects the 1024-int32
            # buffer the 9.2 operator accepts.
            smla_metadata_size=2048,
            attention_backend_family=AttentionBackendFamily.STANDARD,
            cpu_binding_mode=CPUBindingMode.TOPO_AFFINITY,
            default_worker_cls=_DEFAULT_WORKER_CLS,
            device_adaptor_family=DeviceAdaptorFamily.A6,
            device_addressing_mode=DeviceAddressingMode.DIRECT,
            weight_layout_policy=WeightLayoutPolicy.CONFIGURABLE,
            moe_comm_policy=MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY,
            quantization_backend_family=QuantizationBackendFamily.STANDARD,
            native_weight_formats=_FP8_WEIGHT_FORMATS,
            # Explicit whitelist matching the A5 profile pattern.
            # Excluded from A5's set (11):
            # - ADD_RMS_NORM_BIAS_OP (no aclnnAddRmsNormBias on A6)
            # - DSV41_PACKED_CACHE, SCATTER_ND_CACHE_STORE, SCATTER_ND_FP8_CACHE_STORE
            #   (generic cache writes; packed-cache ops are not registered on A6)
            # - FLASH_ATTN_NPU_3 (no A6 model tiling entry)
            # - FLA_GDN_PREFILL, FLA_GDN_PREFILL_CHUNK32, FLA_GDN_RECURRENT_FUSION
            #   (chunk32 fails with EZ0026 on A6; chunk64 is enabled in the Qwen PR)
            # - FOREACH_ADD_V2 (only in-place V1 exists on A6)
            # - GRAPH_MM_REDUCE_SCATTER_FUSION (AIV comm mode rejected on A6)
            # - NPU_TOP_K_TOP_P (no ascend960dt TopKTopP binary)
            # (ATB_EXTENSIONS and ATB_WARMUP are absent from both A5 and A6.)
            capabilities=frozenset(
                {
                    HardwareCapability.AUTO_ENABLE_CUSTOM_OPS,
                    HardwareCapability.CANN_MEGAMOE,
                    HardwareCapability.CANN_MEGAMOE_MXFP,
                    HardwareCapability.DEEPGEMM_MEGA_MOE,
                    HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION,
                    HardwareCapability.DEVICE_LENGTH_FLASH_ATTN,
                    HardwareCapability.CHUNKED_PREFILL_PHASE_SPLIT,
                    HardwareCapability.CLUSTER_CPU_TOPOLOGY,
                    HardwareCapability.DSA_C128_STATE_SMALL_BLOCK_SIZES,
                    HardwareCapability.DSV4_COMPRESSED_CACHE,
                    HardwareCapability.ENGRAM_UNROTATED_GATE,
                    HardwareCapability.ENGRAM_MXFP8,
                    HardwareCapability.DEEPGEMM_MEGA_MHC,
                    HardwareCapability.KIMI_DECODE_FUSED_OPS,
                    HardwareCapability.DYNAMIC_MX_QUANT_FUSION,
                    HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE,
                    HardwareCapability.FP8_ATTENTION,
                    HardwareCapability.CROSS_DP_HBM_ENGRAM,
                    HardwareCapability.INDEXER_QUANT_CACHE,
                    HardwareCapability.FUSED_ROTARY_MUL_INTERLEAVE,
                    HardwareCapability.GRAPH_MULS_ADD_FUSION,
                    HardwareCapability.GRAPH_NORM_QUANT_FUSION,
                    HardwareCapability.LOCAL_KV_COMM_RESOURCE,
                    HardwareCapability.LORA_CUSTOM_OPS,
                    HardwareCapability.MC2_HIERARCHY_COMM,
                    HardwareCapability.MLA_FLASH,
                    HardwareCapability.MLAPO_NATIVE_WEIGHTS,
                    HardwareCapability.MINIMAX_M3_GBSA_METADATA_REUSE,
                    HardwareCapability.MOE_DISPATCH_EXTRA_ARGS,
                    HardwareCapability.MOE_DISPATCH_SHARED_EXPERT_ARGS,
                    HardwareCapability.MM_REDUCE_SCATTER_AI_CPU_INFERENCE,
                    HardwareCapability.MM_REDUCE_SCATTER_BF16,
                    HardwareCapability.MOE_GATING_TOP_K_HASH_VISION,
                    HardwareCapability.NPUGRAPH_EX,
                    HardwareCapability.QWEN4EXP_HC_GATE_MIX_ROW_BLOCK,
                    HardwareCapability.RUNTIME_CUSTOM_OPS,
                    HardwareCapability.STANDARD_MAMBA_PATCH,
                    HardwareCapability.STANDARD_WORKER_PATCHES,
                    HardwareCapability.SWIGLU_OAI_MX_QUANT,
                    HardwareCapability.SUPPORT_TILELANG,
                    HardwareCapability.TRITON_BATCH_MEMCPY,
                    HardwareCapability.UNRESTRICTED_MLAPO,
                    HardwareCapability.BARE_UINT8_FP4_NZ_CAST,
                    HardwareCapability.DISABLE_OP_EARLY_START,
                    HardwareCapability.MHC_PRE_DELIVERED,
                    HardwareCapability.MHC_POST_PTA,
                    # CANN 9.3 delivered/PTA routes for the DSv4 fused ops; A2/A3/A5 keep custom.
                    HardwareCapability.SPARSE_FLASH_ATTENTION_DELIVERED,
                    HardwareCapability.KV_QUANT_SPARSE_FLASH_ATTENTION_DELIVERED,
                    HardwareCapability.INPLACE_PARTIAL_ROTARY_MUL_DELIVERED,
                    HardwareCapability.COMPRESSOR_DELIVERED,
                    HardwareCapability.INDEXER_QUANT_CACHE_DELIVERED,
                    HardwareCapability.MOE_GATING_TOP_K_HASH_PTA,
                    # HardwareCapability.SWIGLU_GROUP_QUANT_DELIVERED,  # disabled: delivered swiglu segfaults (see enum note)
                }
            ),
        ),
    }
)


def get_hardware_profile(device_type: AscendDeviceType) -> HardwareProfile:
    """Return the immutable profile registered for ``device_type``."""

    try:
        return _HARDWARE_PROFILES[device_type]
    except KeyError as exc:
        raise RuntimeError(f"No hardware profile is registered for device type: {device_type}.") from exc


_CURRENT_HARDWARE_PROFILE = get_hardware_profile(get_device_config()._device_type)


def get_current_hardware_profile() -> HardwareProfile:
    """Return the profile selected by the current device configuration."""

    return _CURRENT_HARDWARE_PROFILE
