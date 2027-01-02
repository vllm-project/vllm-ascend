#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
# Adapted from vllm-project/vllm/vllm/worker/worker.py
#

from __future__ import annotations

import functools
import json
import math
import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

import regex as re
import torch
import torch_npu  # noqa: F401
from packaging.version import InvalidVersion, Version
from safetensors import safe_open
from safetensors.torch import load_file
from vllm.logger import logger
from vllm.sequence import IntermediateTensors

import vllm_ascend.envs as envs_ascend
from vllm_ascend.ascend_config import get_ascend_config, is_mega_moe_supported
from vllm_ascend.attention.context_parallel.generic_dcp import get_producer_dcp_validator
from vllm_ascend.device.device_config import (  # noqa: F401
    AscendDeviceType,
    check_ascend_device_type,
    get_ascend_device_type,
    is_950,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightLayoutPolicy, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import CacheConfig, SpeculativeConfig, VllmConfig
else:
    VllmConfig = None

COMPILATION_PASS_KEY = "graph_fusion_manager"
ASCEND_QUANTIZATION_METHOD = "ascend"
COMPRESSED_TENSORS_METHOD = "compressed-tensors"
FP8_METHOD = "fp8"
# Scheme-registry namespace for the ``fp8_mode: "native"`` execution of an
# ``fp8`` checkpoint. Not a quantization config: the mode switch and its
# validation stay in the "fp8" config so it cannot be selected directly.
NATIVE_FP8_METHOD = "fp8_native"
SOC_VERSION_INFERENCE_SERIES = ["Ascend310P3"]
REGISTERED_ASCEND_OPS = {}

ACL_FORMAT_FRACTAL_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29

# Physical KV rows per page accepted by the bundled DeepGEMM paged MQA kernels.
MQA_PAGE_ROWS = (64, 128)
_SPARSE_MQA_MAX_TOKENS = 16384
_C1_MAX_CANDIDATE_BLOCKS = 4096  # TileLang candidate_compact_lengths

_CUSTOM_OP_ENABLED = None
_DEVICE_PRINT_OP_REGISTERED = False
_CURRENT_STREAM = None
_GLOBAL_STREAM = None
_SHARED_EXPERTS_CALCULATION_STREAM = None
_CP_CHUNKEDPREFILL_COMM_STREAM = None
_CP_DECODE_COMM_STREAM = None
_ASCEND_CUSTOMOP_IS_REIGISTERED = False
_DEFAULT_BUFFER_SIZE = 200
_MIN_DP_BUFFER_SIZE = 50
SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME = "sleep_lifecycle_anchor"
SLEEP_LIFECYCLE_ANCHOR_BUFFER_SIZE = 1
_IS_MOE_MODEL = None
_IS_DRAFTER_MOE_MODEL = None
_IS_VL_MODEL = None
_HAS_ROPE = None
_ATNN_CALCULATION_STREAM = None
_CUSTOM_OP_VENDOR_DIR = "custom_transformer"
_CUSTOM_OP_BASE_DIR = (
    os.path.dirname(__file__) if os.path.isabs(__file__) else os.path.abspath(os.path.dirname(__file__))
)
_IS_ROT_WEIGHT_USED = None


def get_pcp_profile_num_tokens(vllm_config: VllmConfig, max_num_tokens: int, max_num_reqs: int) -> int:
    """Keep replicated draft requests when profiling PCP-local prefill.

    Initial profiling runs before KV cache initialization. DFlash and DSpark
    gather global context from the local target outputs for their replicated drafts.
    The runner validates PCP support before using this budget.
    """
    pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
    if pcp_size <= 1:
        return max_num_tokens
    spec = vllm_config.speculative_config

    # PCP: bound replicated decodes, including uneven whole-request sharding.
    # Shared config keeps this bound identical across pipeline stages.
    max_replicated_query = 1 + spec.num_speculative_tokens if spec is not None else 1
    replicated_tokens = min(max_num_tokens, max_num_reqs * max_replicated_query)
    remaining_tokens = max_num_tokens - replicated_tokens
    # DualChunkSwap rounds two chunks per request on each PCP rank.
    profile_tokens = min(
        max_num_tokens,
        replicated_tokens + (remaining_tokens + pcp_size - 1) // pcp_size + 2 * max_num_reqs,
    )

    from vllm.config import CUDAGraphMode

    # Graph mode: the largest enabled prefill capture is a local lower bound.
    compilation_config = vllm_config.compilation_config
    if not vllm_config.model_config.enforce_eager and compilation_config.cudagraph_mode in (
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ):
        # Capture sizes are already PCP-local, including graph padding.
        # Older vLLM versions use the shared token grid instead of a prefill grid.
        prefill_sizes = getattr(compilation_config, "prefill_cudagraph_capture_token_sizes", None)
        if prefill_sizes is None:
            prefill_sizes = compilation_config.cudagraph_capture_sizes
        profile_tokens = max(profile_tokens, max(prefill_sizes or [], default=0))
    return profile_tokens


def model_supports_dcp(model_config: Any) -> bool:
    """Whether the model's attention backend supports DCP."""
    return (
        getattr(model_config, "use_mla", False)
        or model_uses_sfa_sparse(model_config)
        or get_producer_dcp_validator(model_config) is not None
    )


def extract_dsv4_layer_index(config: Any, layer_name: str) -> int:
    """Extract DSV4 index for config per-layer arrays.

    Runtime module names keep their original MTP namespace, e.g. ``mtp.0``.
    When indexing config-level arrays such as ``compress_ratios``, MTP layers
    are addressed after the main model layers.
    """
    from vllm.model_executor.models.utils import extract_layer_index

    layer_idx = extract_layer_index(layer_name)
    # TODO(zzzzwwjj): the layer idx of mtp should be aligned with vLLM
    if ".mtp." in f".{layer_name}." and layer_idx < config.num_hidden_layers:
        return config.num_hidden_layers + layer_idx
    return layer_idx


def get_dsv4_spec_layer_idx_from_weight_name(config: Any, weight_name: str) -> int | None:
    """Return local MTP layer index for DSV4 checkpoint weight names."""
    if weight_name.startswith("mtp."):
        return int(weight_name.split(".")[1])
    return None


def get_dsv4_compress_ratio(config: Any, layer_idx: int) -> int:
    """Return DSV4 compress ratio, treating unspecified MTP layers as dense."""
    compress_ratios = getattr(config, "compress_ratios", None)
    if compress_ratios is None or layer_idx >= len(compress_ratios):
        return 0
    return compress_ratios[layer_idx]


def dsv4_skips_indexer_topk(config: Any, layer_idx: int, pp_start_layer: int | None = None) -> bool:
    """Whether a main-model V4 layer reuses another Indexer's Top-K indices.

    Each PP stage anchors its local cache at its first C4 layer. Later C4
    layers keep the configured global reuse schedule.
    """
    if not getattr(config, "use_index_cache", False) or get_dsv4_compress_ratio(config, layer_idx) != 4:
        return False
    compress_ratios = getattr(config, "compress_ratios", None) or []
    indexer_seq_idx = sum(ratio == 4 for ratio in compress_ratios[:layer_idx])
    pattern = getattr(config, "index_topk_pattern", None)
    if pattern is None:
        freq = getattr(config, "index_topk_freq", 1)
        skip_topk = max(indexer_seq_idx - 1, 0) % freq != 0
    else:
        assert pattern[0] == "F", "index_topk_pattern must start with 'F'"
        skip_topk = indexer_seq_idx < len(pattern) and pattern[indexer_seq_idx] == "S"
    if skip_topk and pp_start_layer is not None:
        # C128 and dense stage-start layers cannot initialize this buffer.
        # Override only the first local C4, not the rest of the reuse group.
        return any(ratio == 4 for ratio in compress_ratios[pp_start_layer:layer_idx])
    return skip_topk


def is_deepseek_v41(hf_config: Any) -> bool:
    """Identify the released V4.1 config at the model boundary."""
    model_types = ("deepseek_v41", "deepseek_v41_text")
    if isinstance(hf_config, dict):
        return hf_config.get("model_type") in model_types or is_deepseek_v41(hf_config.get("text_config"))
    # SpeculativeConfig may overwrite the instance model_type for DSpark.
    # The upstream flattened config class still identifies the V4.1 checkpoint.
    return (
        getattr(type(hf_config), "model_type", None) in model_types
        or getattr(hf_config, "model_type", None) in model_types
        or (getattr(hf_config, "text_config", None) is not None and is_deepseek_v41(hf_config.text_config))
    )


def normalize_deepseek_v41_config(hf_config: Any) -> Any:
    """Prepare runtime defaults not supplied by upstream's released config."""
    for name, default in (("num_hash_layers", 0), ("n_group", 1), ("topk_group", 1)):
        if not hasattr(hf_config, name):
            setattr(hf_config, name, default)
    rope = dict(getattr(hf_config, "rope_parameters", None) or {})
    for name, value in {
        "factor": 1.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": getattr(hf_config, "max_position_embeddings", 1048576),
        "rope_theta": getattr(hf_config, "rope_theta", 10000.0),
    }.items():
        rope.setdefault(name, value)
    hf_config.rope_parameters = rope
    hf_config.image_sentinel_base_id = getattr(hf_config, "image_token_id", 129264)
    hf_config.image_pad_token_id = hf_config.image_sentinel_base_id + 1
    supported_rotation = {
        "value_projection_rotated": True,
        "value_basis": "quarot_global",
        "key_and_gate_basis": "original",
        "runtime_delta_rotation": False,
    }
    rotation = getattr(hf_config, "engram_rotation_config", None) or supported_rotation
    hf_config.engram_rotation_config = dict(rotation)
    return hf_config


def supports_mqa_heads(heads: int, *, dense: bool) -> bool:
    max_heads = 64 if dense else 32
    return 4 <= heads <= max_heads and heads % 4 == 0


def get_config_value(config: Any, name: str, default: Any = None) -> Any:
    """Read one field from either an HF config object or a raw config dict."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


@functools.cache
def _supports_deepselect_outputs(index_topk: int, candidate_blocks: int) -> bool:
    try:
        from deep_select import get_stride_requirement, topk  # type: ignore[import-not-found]

        if not callable(topk) or not callable(get_stride_requirement):
            return False
        _, alignment = get_stride_requirement()
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning("DeepSelect is unavailable. Using the QLI indexer. %s", exc)
        return False

    # Both shared outputs have contiguous int32 rows. DeepSelect specifies strides in bytes.
    return all(width * torch.int32.itemsize % alignment == 0 for width in (index_topk, candidate_blocks))


def _has_deepgemm_mqa() -> bool:
    """Check for the dependencies and paged MQA APIs used by the V4.1 indexer."""
    from vllm_ascend.ops.tilelang import HAS_TILELANG
    from vllm_ascend.third_party.deepgemm import load_deepgemm

    if not HAS_TILELANG or find_spec("tile_kernels") is None:
        return False

    try:
        module = load_deepgemm()
    except (ImportError, OSError, RuntimeError):
        return False

    # The C1 dense producer and sparse consumers share the same indexer path.
    return all(
        callable(getattr(module, op, None))
        for op in (
            "get_paged_mqa_logits_metadata",
            "fp8_fp4_paged_mqa_logits",
            "get_paged_sparse_mqa_logits_metadata",
            "fp8_fp4_paged_sparse_mqa_logits",
        )
    )


def use_deepselect_indexer(vllm_config: VllmConfig | None) -> bool:
    """Select the V4.1 MQA backend for index selection and metadata preparation."""
    # C1 candidate plans are local to a worker and are not carried by PP transport.
    # Under CP, local SWA write slots can be absent or mark live queries as padding.
    if (
        vllm_config is None
        or vllm_config.parallel_config.pipeline_parallel_size != 1
        or vllm_config.parallel_config.prefill_context_parallel_size != 1
        or vllm_config.parallel_config.decode_context_parallel_size != 1
        or vllm_config.kernel_config.sparse_indexer_topk_backend != "deep_select"
    ):
        return False

    model_config = vllm_config.model_config
    text_config = model_config.hf_text_config
    max_context = model_config.max_model_len
    topk = int(get_config_value(text_config, "index_topk"))
    ratios = get_config_value(text_config, "compress_ratios")[: get_config_value(text_config, "num_hidden_layers")]
    sources = get_config_value(text_config, "index_source_layer_ids")
    candidate_source = get_config_value(text_config, "candidate_source_layer_id")
    index_layers = {i: ratios[i] for i in sources if 0 <= i < len(ratios) and ratios[i] in (1, 2)}
    # Only the C1 candidate producer uses dense MQA. C2 always uses dense MQA.
    uses_sparse_mqa = any(ratio == 1 and layer != candidate_source for layer, ratio in index_layers.items())
    heads = int(get_config_value(text_config, "index_n_heads"))
    if not index_layers or not supports_mqa_heads(heads, dense=not uses_sparse_mqa):
        return False

    page_tokens = vllm_config.cache_config.block_size
    index_ratios = set(index_layers.values())
    if any(page_tokens % ratio or page_tokens // ratio not in MQA_PAGE_ROWS for ratio in index_ratios):
        return False
    # Use the same backend for query metadata, the producer and all consumers.
    blocks = 0
    if 1 in index_ratios:
        block_size = int(get_config_value(text_config, "candidate_block_size"))
        blocks = int(get_config_value(text_config, "candidate_topk_blocks"))
        candidate_tokens = blocks * block_size
        if (
            block_size not in (8, 16)
            or not 0 < blocks <= _C1_MAX_CANDIDATE_BLOCKS
            or not 0 < topk <= candidate_tokens <= max_context
            or (uses_sparse_mqa and (candidate_tokens > _SPARSE_MQA_MAX_TOKENS or blocks % (page_tokens // block_size)))
        ):
            return False
    if 2 in index_ratios and max_context // 2 < topk:
        return False
    return _has_deepgemm_mqa() and _supports_deepselect_outputs(topk, blocks)


def model_uses_kimi_kda(model_config: Any | None) -> bool:
    text = getattr(model_config, "hf_text_config", None)
    return getattr(text, "model_type", None) in ("kimi_linear", "kimi_k31") and bool(
        getattr(text, "linear_attn_config", None)
    )


def model_uses_kpool_indexer(model_config: Any | None) -> bool:
    """Return True for GLM-5.3-Flash style kpool indexer models.

    Those models expose ``index_topk`` like DeepSeek SFA but use a kpool
    indexer over a hybrid MLA + KDA cache. Its cache geometry is
    independent of the LightningIndexer layout used by other SFA models.
    """
    return any(hasattr(getattr(model_config, attr, None), "index_kpool") for attr in ("hf_text_config", "hf_config"))


def model_uses_sfa_sparse(model_config: Any | None, *, include_kpool: bool = False) -> bool:
    hf_text_config = getattr(model_config, "hf_text_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    if hf_text_config is None:
        return False
    if not include_kpool and model_uses_kpool_indexer(model_config):
        return False
    return (
        hasattr(hf_text_config, "index_topk")
        and not hasattr(hf_text_config, "compress_ratios")
        and not hasattr(hf_config, "compress_ratios")
    )


def should_reuse_topk(config: Any, layer_id: int) -> bool:
    """Return whether a layer reuses Top-K indices computed earlier."""
    index_topk_pattern = getattr(config, "index_topk_pattern", None)
    if index_topk_pattern is None:
        index_topk_freq = getattr(config, "index_topk_freq", 1)
        index_skip_topk_offset = getattr(config, "index_skip_topk_offset", 2)
        return max(layer_id - index_skip_topk_offset + 1, 0) % index_topk_freq != 0
    return 0 <= layer_id < len(index_topk_pattern) and index_topk_pattern[layer_id] == "S"


def enable_sfa_dcp(vllm_config: VllmConfig) -> bool:
    """Select DCP for the main SFA cache independently of the indexer layout."""
    return vllm_config.parallel_config.decode_context_parallel_size > 1 and model_uses_sfa_sparse(
        vllm_config.model_config, include_kpool=True
    )


def enable_sfa_dcp_replicated_indexer(vllm_config: VllmConfig | None = None) -> bool:
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return False

    parallel_config = vllm_config.parallel_config
    return parallel_config.decode_context_parallel_size > 1 and model_uses_sfa_sparse(vllm_config.model_config)


def enable_sfa_dcp_sharded_indexer(vllm_config: VllmConfig | None = None) -> bool:
    """Kimi's uncompressed indexer uses the same token owners as MLA."""
    if vllm_config is None:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
    text = vllm_config.model_config.hf_text_config
    return enable_sfa_dcp_replicated_indexer(vllm_config) and getattr(text, "model_type", None) in (
        "kimi_linear",
        "kimi_k31",
    )


def clear_enable_sp():
    enable_pcp_o_proj_weight_sharding.cache_clear()
    enable_pcp_embedding_lmhead_weight_sharding.cache_clear()
    _libc_getenv.cache_clear()


_IS_RC_DEVICE: bool | None = None


def is_rc_device() -> bool:
    """Return True if the 310P NPU runs in Root Complex (RC) mode.

    RC mode (e.g. Atlas 200I Pro): host and NPU share memory. EP mode
    (e.g. Atlas 300I DUO on PCIe): ``lspci`` output typically contains
    ``accelerators``.
    """
    global _IS_RC_DEVICE
    if not get_current_hardware_profile().supports(HardwareCapability.RC_DEVICE_DISCOVERY):
        return False
    if _IS_RC_DEVICE is not None:
        return _IS_RC_DEVICE

    try:
        import subprocess

        result = subprocess.run(["lspci"], capture_output=True, text=True, check=True)
        _IS_RC_DEVICE = not any("accelerators" in line.strip() for line in result.stdout.splitlines())
    except (subprocess.CalledProcessError, FileNotFoundError):
        _IS_RC_DEVICE = False
    return _IS_RC_DEVICE


def register_device_print() -> None:
    global _DEVICE_PRINT_OP_REGISTERED

    if _DEVICE_PRINT_OP_REGISTERED:
        return

    if not enable_custom_op():
        raise RuntimeError(
            "device_print requires _C_ascend.device_print ops to be available "
            "when custom ops are enabled in the current Ascend build."
        )

    try:
        from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

        _register_effectful_op(torch.ops._C_ascend.device_print.default, _EffectType.ORDERED)
        _register_effectful_op(torch.ops._C_ascend.device_print_tensor.default, _EffectType.ORDERED)
        _DEVICE_PRINT_OP_REGISTERED = True
    except AttributeError as exc:
        raise RuntimeError(
            "device_print requires _C_ascend.device_print ops to be available "
            "when custom ops are enabled in the current Ascend build."
        ) from exc


def device_print(
    value: torch.Tensor | int | float | bool | str | torch.dtype | torch.device | torch.Size,
) -> None:
    """Print one value from a device callback.

    This helper is intended for debugging. To stay replay-safe under
    ``torch.npu.graph`` capture/replay, the underlying callback payloads are
    retained instead of being reclaimed after the first host callback runs.
    Avoid using it in hot paths or long-running high-frequency loops, otherwise
    there may be memory issues due to too many retained payloads.

    Supported usage:

        >>> from vllm_ascend.utils import device_print, register_device_print
        >>> register_device_print()
        >>> device_print(x)
        >>> device_print("already formatted text")
        >>> device_print(7)

    Unsupported usage:

        >>> device_print("x =", x)
        >>> device_print("This is ", x, "and this is ", y)

    If you need device-time tensor values, pass the tensor itself. If you need
    text, pass one final string that is already formatted.

    Tensor values are copied to host on the current stream before the callback
    prints them, so printing remains ordered with respect to the surrounding
    device work.

    DO NOT FORMAT A DEVICE TENSOR INTO A STRING YOURSELF AND THEN PRINT, for example:

        >>> device_print(f"x = {x}")
        >>> device_print("x = " + str(x))
    """
    if isinstance(value, torch.Tensor):
        torch.ops._C_ascend.device_print_tensor(value)
    elif isinstance(value, (str, int, float, bool, torch.dtype, torch.device, torch.Size)):
        torch.ops._C_ascend.device_print(str(value))
    else:
        raise TypeError(
            f"Unsupported device_print value type: {type(value)!r}. "
            "Use exactly one argument: device_print(tensor), device_print('formatted text')."
        )


# Minimum number of dimensions a matmul weight needs for both k and n dims to exist.
MIN_MATMUL_WEIGHT_NDIMS = 2
# Size of a singleton dimension (k=1 or n=1), unsupported by aclnnMatmulWeightNZ.
SINGLETON_DIM_SIZE = 1


def _should_trans_nz(weight: torch.Tensor) -> bool:
    # FP32 cannot use NZ.
    if weight.dtype == torch.float32:
        return False

    # meta tensor only keeps shape/dtype meta info without physical memory, it is not necessary to trans it to NZ
    if weight.is_meta:
        return False

    # aclnnMatmulWeightNZ does not support matrices whose reduction/output
    # dimension is one (k=1 or n=1). Keep these weights in ND format so the
    # subsequent linear/matmul dispatch does not select the NZ-only path.
    if weight.ndim >= MIN_MATMUL_WEIGHT_NDIMS and (
        weight.shape[-1] == SINGLETON_DIM_SIZE or weight.shape[-2] == SINGLETON_DIM_SIZE
    ):
        return False

    # Some hardware profiles require NZ weight layout.
    if get_current_hardware_profile().weight_layout_policy is WeightLayoutPolicy.FORCE_NZ:
        return True

    # Get config value instead of env
    config = get_ascend_config()
    nz_mode = config.weight_nz_mode

    # NZ is disabled when mode is 0.
    if not nz_mode:
        return False

    # BF16/FP16 convert only when nz_mode == 2.
    if weight.dtype in {torch.bfloat16, torch.float16}:
        return nz_mode == 2

    # Quantized or other supported dtypes convert by default.
    return True


def is_internal_npu_format(tensor: torch.Tensor) -> bool:
    """Whether a tensor's storage uses a device-internal layout rather than ND.

    FRACTAL_NZ is not a single format: a weight cast with
    ``customize_dtype``/``input_dtype`` reports a C0 variant such as
    FRACTAL_NZ_C0_16, so checking against FRACTAL_NZ alone misses it.
    """
    if tensor.device.type != "npu":
        return False
    return int(torch_npu.get_npu_format(tensor)) not in (0, ACL_FORMAT_FRACTAL_ND)


def empty_like_preserving_npu_format(tensor: torch.Tensor) -> torch.Tensor:
    """Allocate like ``torch.empty_like`` while keeping the NPU storage format."""
    if tensor.device.type != "npu":
        return torch.empty_like(tensor)

    # ACLNN-only devices force allow_internal_format=False, so torch.empty_like
    # silently converts internal formats such as FRACTAL_NZ_C0_16 to ND. Use
    # the explicit NPU allocator to preserve the expert's storage format.
    assert tensor.storage_offset() == 0, (
        "EPLB expert buffer allocation requires an offset-0 source "
        f"tensor, but got storage_offset={tensor.storage_offset()}"
    )

    result = torch_npu.empty_with_format(
        size=tensor.size(),
        dtype=tensor.dtype,
        layout=tensor.layout,
        device=tensor.device,
        acl_format=int(torch_npu.get_npu_format(tensor)),
    )

    assert result.stride() == tensor.stride(), (
        "EPLB expert buffer allocation must preserve the source stride, "
        f"but got source={tensor.stride()} and buffer={result.stride()}"
    )
    return result


def transpose_expert_weight_last_two_dims(weight: torch.Tensor) -> torch.Tensor:
    """Swap the last two dims into the NPU runtime layout."""
    return weight.transpose(-2, -1).contiguous()


# NZ conversion policy:
# - 310P: always convert supported weights to FRACTAL_NZ
# - non-310P: follow additional_config.weight_nz_mode
# - FP32: never convert
# - meta tensor: never convert
def maybe_trans_nz(
    weight: torch.Tensor,
    customize_dtype: torch.dtype | None = None,
    input_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if not _should_trans_nz(weight):
        return weight
    kwargs = {}
    if customize_dtype is not None:
        kwargs["customize_dtype"] = customize_dtype
    if input_dtype is not None:
        kwargs["input_dtype"] = input_dtype
    return torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ, **kwargs)


def maybe_trans_nz_with_scale(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    transpose_dims: tuple[int, ...],
    *,
    customize_dtype: torch.dtype | None = None,
    input_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transpose weight/scale and convert to FRACTAL_NZ when NZ applies.

    Preserves the pre-NZ non-contiguous layout when NZ is disabled.
    """
    weight = weight.transpose(*transpose_dims)
    weight_scale = weight_scale.transpose(*transpose_dims)
    if not _should_trans_nz(weight):
        return weight, weight_scale
    weight = weight.contiguous()
    weight_scale = weight_scale.contiguous()
    kwargs = {}
    if customize_dtype is not None:
        kwargs["customize_dtype"] = customize_dtype
    if input_dtype is not None:
        kwargs["input_dtype"] = input_dtype
    weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ, **kwargs)
    return weight, weight_scale


# ---------------------------------------------------------------------------
# ZN (K-major int8 fractal) layout for the 310P quant_batch_matmul_v3 consumer.
# CANN 9.0.0 has no plain FRACTAL_ZN ACL enum (only the RNN/LSTM variants), so
# "ZN" is this byte layout carried under FRACTAL_NZ (id 29) with a logical
# [K, N] view:
#   standard: zn[k // 32, n // 16, n % 16, k % 32]  (storage [K1, N1, 16, 32])
#   compact K-tail: when K % 32 != 0, an [N1, N0, K_tail] section is appended
#                   (total bytes = K * N, no zero padding)
#   blocked: when N1 > BLOCKED_N1, N is split into column blocks of <= 65280
#            columns, each block standard-ZN, concatenated (per-block K1 stride)
# Reference: quant-batch-matmul/device_tests/generate_data.py
ZN_N0 = 16
ZN_K0 = 32
BLOCKED_N1 = 4080  # kernel's BLOCKED_ZN_NG (config.h)
MAX_N_PER_BLOCK = BLOCKED_N1 * ZN_N0  # 65280 columns per blocked-ZN block


def _zn_standard_bytes(weight: torch.Tensor) -> torch.Tensor:
    """Flat ZN bytes of a [K, N] int8 tensor (full K0-groups + compact K-tail).

    Pure tensor ops (CPU or NPU); returns a contiguous 1-D tensor with
    K * N elements. Mirrors generate_data.py::_nd_to_standard_zn.
    """
    assert weight.dim() == 2 and weight.dtype == torch.int8
    K, N = weight.shape
    assert N % ZN_N0 == 0, f"N={N} must be divisible by {ZN_N0}"
    k_aligned = (K // ZN_K0) * ZN_K0
    k_tail = K - k_aligned
    parts = []
    if k_aligned > 0:
        full = weight[:k_aligned].reshape(k_aligned // ZN_K0, ZN_K0, N // ZN_N0, ZN_N0)
        parts.append(full.permute(0, 2, 3, 1).contiguous().reshape(-1))
    if k_tail > 0:
        partial = weight[k_aligned:].t().reshape(N // ZN_N0, ZN_N0, k_tail)
        parts.append(partial.contiguous().reshape(-1))
    if not parts:
        return weight.new_empty(0, dtype=weight.dtype)
    return torch.cat(parts)


def _zn_blocked_bytes(weight: torch.Tensor) -> torch.Tensor:
    """Flat blocked-ZN bytes for N1 > BLOCKED_N1 (N > 65280).

    Each column block of up to MAX_N_PER_BLOCK columns is standard-ZN with
    the block's own N1; blocks concatenate in N order (no padding).
    Mirrors generate_data.py::_nd_to_blocked_zn; requires K % 32 == 0.
    """
    assert weight.dim() == 2 and weight.dtype == torch.int8
    K, N = weight.shape
    assert N % ZN_N0 == 0
    assert K % ZN_K0 == 0, "blocked ZN requires K % 32 == 0"
    blocks = []
    for col in range(0, N, MAX_N_PER_BLOCK):
        blocks.append(_zn_standard_bytes(weight[:, col : col + MAX_N_PER_BLOCK]))
    return torch.cat(blocks)


def nd_to_zn(weight: torch.Tensor) -> torch.Tensor:
    """Convert an [N, K] int8 ND weight into the ZN layout.

    Returns a FRACTAL_NZ (acl_format=29) tensor with a logical [K, N] view
    whose physical bytes are the ZN sequence (standard or blocked by N1) --
    exactly what quant_batch_matmul_v3 consumes with transpose_x2=False.
    Tagging mirrors the device-test idiom (run_one.py): empty_with_format on
    the logical [K, N] shape + copy_memory_ of the K*N-byte flat buffer.
    """
    assert weight.dim() == 2, f"expected a 2-D [N, K] weight, got {weight.shape}"
    assert weight.dtype == torch.int8, f"expected int8, got {weight.dtype}"
    N, K = weight.shape
    assert N % ZN_N0 == 0, f"N={N} must be divisible by {ZN_N0} (quant_batch_matmul_v3 ZN contract)"
    weight_kn = weight.t().contiguous()  # [K, N] view for the byte mapping
    if N // ZN_N0 > BLOCKED_N1:
        bytes_flat = _zn_blocked_bytes(weight_kn)
    else:
        bytes_flat = _zn_standard_bytes(weight_kn)
    zn = torch_npu.empty_with_format((K, N), dtype=torch.int8, device=weight.device, acl_format=ACL_FORMAT_FRACTAL_NZ)
    torch_npu.copy_memory_(zn, bytes_flat.contiguous())
    return zn


def nz_to_zn(weight: torch.Tensor) -> torch.Tensor:
    """Reinterpret a FRACTAL_NZ int8 weight (logical [N, K]) as ZN.

    The [K, N] transposed view of the NZ tensor carries the K-major ZN byte
    order, so only a logical transpose is needed (no bytes move).
    """
    assert weight.dim() == 2 and weight.dtype == torch.int8
    N, K = weight.shape
    assert N % ZN_N0 == 0 and K % ZN_K0 == 0
    return weight.transpose(0, 1)


def maybe_trans_zn(weight: torch.Tensor) -> torch.Tensor:
    """Pack resident 310P INT8 weights into the [K, N] view used by custom QBM."""
    if weight.device.type != "npu" or weight.dtype != torch.int8:
        return weight
    if not get_current_hardware_profile().supports(HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS):
        return weight
    return nd_to_zn(weight)


def _round_up(x: int, align: int):
    # round up x to align, for example, if align is 16, x will be rounded up to 16, 32, 48, etc.
    # input: 15, 16 -> output: 16
    # input: 17, 16 -> output: 32
    # input: 30, 16 -> output: 32
    # input: 33, 16 -> output: 48
    # ...
    return (x + align - 1) // align * align


def _prepend_env_path(env_name: str, path: str) -> None:
    current_value = os.environ.get(env_name, "")
    path_entries = [entry for entry in current_value.split(":") if entry]
    if path not in path_entries:
        path_entries.insert(0, path)
        os.environ[env_name] = ":".join(path_entries)


def bootstrap_custom_op_env(*, include_vendor_lib: bool = False) -> None:
    vendor_path = os.path.join(_CUSTOM_OP_BASE_DIR, "_cann_ops_custom", "vendors", _CUSTOM_OP_VENDOR_DIR)
    if not os.path.exists(vendor_path):
        return
    _prepend_env_path("ASCEND_CUSTOM_OPP_PATH", vendor_path)

    if include_vendor_lib:
        vendor_lib_path = os.path.join(vendor_path, "op_api", "lib")
        if os.path.exists(vendor_lib_path):
            _prepend_env_path("LD_LIBRARY_PATH", vendor_lib_path)


@lru_cache(maxsize=1)
def bootstrap_flashinfer_op_env() -> None:
    """Import flashinfer before CANN snapshots ``ASCEND_CUSTOM_OPP_PATH``.

    The wheel registers its vendor directories at import time, but CANN
    reads the variable once at the first NPU call -- the attention path's
    lazy import is too late. No-op when the wheel is absent.
    """
    try:
        if find_spec("flashinfer") is None:
            return
        import flashinfer  # noqa: F401
    except Exception:
        logger.warning(
            "flashinfer package found but failed to import; "
            "the INT8 KV cache (C8) path will not be available. "
            "Fix or uninstall the flashinfer package if this is unexpected."
        )


def _custom_pad(x, pad_dims):
    # pad the input tensor to the shape of pad_dims
    # input: (13, 30), pad_dims: [0, 2, 0, 3]
    # output: (16, 32)
    return torch.nn.functional.pad(x, pad_dims)


def _custom_reshape(x, target_shape):
    # reshape the input tensor to the shape of target_shape
    # input: (16, 32), target_shape: [1, 16, 2, 16]
    # output: (1, 16, 2, 16)
    return x.reshape(target_shape)


def _custom_transpose(x, dim1, dim2):
    # transpose the input tensor
    # input: (1, 16, 2, 16), dim1: 1, dim2: 2
    # output: (1, 2, 16, 16)
    return x.transpose(dim1, dim2)


def nd_to_nz_2d(in_tensor: torch.Tensor) -> torch.Tensor:
    # in_tensor: (13, 30)
    aux_dims = [1, 0, 0, 16]
    # aux_dims[1]: 16
    aux_dims[1] = _round_up(in_tensor.size(0), 16)
    # aux_dims[2]: 2
    aux_dims[2] = _round_up(in_tensor.size(1), 16) // 16

    # after: aux_dims: [1, 16, 2, 16]

    pad_dims = [0, 0, 0, 0]
    # pad_dims[1]: 2
    pad_dims[1] = _round_up(in_tensor.size(1), 16) - in_tensor.size(1)
    # pad_dims[3]: 3
    pad_dims[3] = _round_up(in_tensor.size(0), 16) - in_tensor.size(0)

    # after: pad_dims: [0, 2, 0, 3]

    # return: (1, 2, 16, 16)
    return _custom_transpose(_custom_reshape(_custom_pad(in_tensor, pad_dims), aux_dims), 1, 2).contiguous()


def nd_to_nz_spec(mask_tensor: torch.Tensor) -> torch.Tensor:
    num_tokens = mask_tensor.shape[0]
    max_seq_len = mask_tensor.shape[1]

    tokens_pad = (num_tokens + 15) // 16 * 16
    max_seq_len_pad = (max_seq_len + 15) // 16 * 16

    mask_tensor_pad = torch.zeros((1, tokens_pad, max_seq_len_pad), dtype=mask_tensor.dtype, device=mask_tensor.device)
    mask_tensor_pad[0][:num_tokens, :max_seq_len] = mask_tensor
    mask = mask_tensor_pad.reshape((1, tokens_pad, max_seq_len_pad // 16, 16)).permute(0, 2, 1, 3)
    return mask


def aligned_16(tensor: torch.Tensor):
    """Aligned tensor for 310P"""

    # Get the size of the current 0th dimension
    n = tensor.size(0)

    # Calculate the aligned size
    n_aligned = ((n + 15) // 16) * 16

    # If already aligned, return the original tensor
    if n == n_aligned:
        return tensor

    # Create a new tensor with shape (n_aligned, H, W) and fill it with zeros
    new_tensor = torch.zeros(n_aligned, *tensor.shape[1:], dtype=tensor.dtype, device=tensor.device)

    # Copy the original tensor to the first N positions of the new tensor
    new_tensor[:n] = tensor

    return new_tensor


def enable_custom_op():
    """
    Enable lazy init for vllm_ascend_C to avoid early initialization of CANN's RTS component.
    Ensure that ASCEND_RT_VISIBLE_DEVICES can be dynamically modified before torch.npu.set_device().
    """
    import vllm.envs as envs

    global _CUSTOM_OP_ENABLED

    if _CUSTOM_OP_ENABLED is not None:
        return _CUSTOM_OP_ENABLED

    # There are some customed operators which aren't implemented
    # with batch invariant in vllm-ascend, we need to disable them.
    if envs.VLLM_BATCH_INVARIANT or not get_current_hardware_profile().supports(HardwareCapability.RUNTIME_CUSTOM_OPS):
        _CUSTOM_OP_ENABLED = False
        return _CUSTOM_OP_ENABLED

    try:
        if not torch.compiler.is_compiling():
            bootstrap_custom_op_env()
        # isort: off
        # register custom ops into torch_library here
        import vllm_ascend.vllm_ascend_C  # type: ignore  # noqa: F401

        # register the meta implementation for custom kernel if necessary
        import vllm_ascend.meta_registration  # type: ignore  # noqa: F401

        # isort: on
        _CUSTOM_OP_ENABLED = True
    except ImportError as e:
        # A CPU-only environment (CPU UTs, a wheel imported without an NPU
        # present) never has the compiled extension, and that is expected:
        # report it at debug level there instead of warning on every import.
        npu_available = hasattr(torch, "npu") and hasattr(torch.npu, "is_available") and torch.npu.is_available()
        level = logger.warning if npu_available else logger.debug
        # Prefer the extension's rpath for vendor op_api loading. Only fall back
        # to mutating LD_LIBRARY_PATH when the import proves it is still needed.
        if (not torch.compiler.is_compiling()) and "libcust_opapi.so" in str(e):
            try:
                bootstrap_custom_op_env(include_vendor_lib=True)
                import vllm_ascend.meta_registration  # type: ignore  # noqa: F401
                import vllm_ascend.vllm_ascend_C  # type: ignore  # noqa: F401

                _CUSTOM_OP_ENABLED = True
            except ImportError:
                _CUSTOM_OP_ENABLED = False
                level(
                    "Failed to register custom ops, all custom ops will be disabled. "
                    "The custom ops library might not be installed or the environment is not configured correctly. "
                    "Please check the custom ops installation and environment variables."
                )
        else:
            _CUSTOM_OP_ENABLED = False
            level(
                "Failed to register custom ops, all custom ops will be disabled. "
                "error=%s. "
                "The custom ops library might not be installed or the environment is not configured correctly. "
                "Please check the custom ops installation and environment variables.",
                e,
            )
    return _CUSTOM_OP_ENABLED


def find_hccl_library() -> str:
    """
    We either use the library file specified by the `HCCL_SO_PATH`
    environment variable, or we find the library file brought by PyTorch.
    After importing `torch`, `libhccl.so` can be
    found by `ctypes` automatically.
    """
    so_file = envs_ascend.HCCL_SO_PATH

    # manually load the hccl library
    if so_file:
        logger.info("Found hccl from environment variable HCCL_SO_PATH=%s", so_file)
    else:
        if torch.version.cann is not None:
            so_file = "libhccl.so"
        else:
            raise ValueError("HCCL only supports Ascend NPU backends.")
        logger.info("Found hccl from library %s", so_file)
    return so_file


def current_stream() -> torch.npu.Stream:
    """
    replace `torch.npu.current_stream()` with `vllm.utils.current_stream()`.
    it turns out that `torch.npu.current_stream()` is quite expensive,
    as it will construct a new stream object at each call.
    here we patch `torch.npu.set_stream` to keep track of the current stream
    directly, so that we can avoid calling `torch.npu.current_stream()`.

    """
    global _CURRENT_STREAM
    if _CURRENT_STREAM is None:
        # when this function is called before any stream is set,
        # we return the default stream.
        _CURRENT_STREAM = torch.npu.current_stream()
    return _CURRENT_STREAM


def _busy_stream_ids(device: torch.device) -> set[int]:
    from vllm.utils.torch_utils import current_stream as vllm_current_stream

    # Different Python wrappers can refer to the same stream in the NPU pool.
    busy = {
        torch.npu.default_stream(device).stream_id,
        torch.accelerator.current_stream(device.index).stream_id,
    }
    vllm_stream = vllm_current_stream()
    if vllm_stream.device == device:
        busy.add(vllm_stream.stream_id)
    return busy


def _allocate_aux_stream(device: torch.device, name: str, busy: set[int]) -> torch.Stream:
    for _ in range(len(busy) + 1):
        stream = torch.Stream(device=device)
        if stream.stream_id not in busy:
            return stream
    raise RuntimeError(f"Could not allocate a separate {name} stream on {device}")


def get_aux_stream(device: torch.device, name: str, *, avoid_current: bool = False) -> torch.Stream:
    """Share a named stream within a workspace, avoiding default/current pool aliases."""
    from vllm.v1.worker.workspace import current_workspace_manager

    def allocate() -> list[torch.Stream]:
        return [_allocate_aux_stream(device, name, _busy_stream_ids(device))]

    slot = current_workspace_manager().get_persistent_resource(("ascend_aux_stream", device, name), allocate)
    stream = slot[0]
    if avoid_current:
        busy = _busy_stream_ids(device)
        if stream.stream_id in busy:
            replacement = _allocate_aux_stream(device, name, busy)
            replacement.wait_stream(stream)
            slot[0] = replacement
            stream = replacement
    return stream


def global_stream() -> torch.npu.Stream:
    global _GLOBAL_STREAM
    if _GLOBAL_STREAM is None:
        # when this function is called before any stream is set,
        # we return the default stream.
        _GLOBAL_STREAM = torch_npu.npu.Stream()
    return _GLOBAL_STREAM


def shared_experts_calculation_stream() -> torch.npu.Stream:
    global _SHARED_EXPERTS_CALCULATION_STREAM
    if _SHARED_EXPERTS_CALCULATION_STREAM is None:
        # when this function is called before any stream is set,
        # we return the default stream.
        _SHARED_EXPERTS_CALCULATION_STREAM = torch_npu.npu.Stream()
    return _SHARED_EXPERTS_CALCULATION_STREAM


def cp_chunkedprefill_comm_stream() -> torch.npu.Stream:
    global _CP_CHUNKEDPREFILL_COMM_STREAM
    if _CP_CHUNKEDPREFILL_COMM_STREAM is None:
        _CP_CHUNKEDPREFILL_COMM_STREAM = torch_npu.npu.Stream()
    return _CP_CHUNKEDPREFILL_COMM_STREAM


def cp_decode_comm_stream() -> torch.npu.Stream:
    global _CP_DECODE_COMM_STREAM
    if _CP_DECODE_COMM_STREAM is None:
        _CP_DECODE_COMM_STREAM = torch_npu.npu.Stream()
    return _CP_DECODE_COMM_STREAM


def attention_calculation_stream() -> torch.npu.Stream:
    global _ATNN_CALCULATION_STREAM
    if _ATNN_CALCULATION_STREAM is None:
        _ATNN_CALCULATION_STREAM = torch_npu.npu.Stream()
    return _ATNN_CALCULATION_STREAM


def adapt_patch(is_global_patch: bool = False):
    if is_global_patch:
        from vllm_ascend.patch import platform  # noqa: F401
    else:
        from vllm_ascend.patch import worker  # noqa: F401


def setup_ascend_local_comm_res(user_device_id: int, kv_transfer_config: Any | None) -> None:
    """Load the physical NPU endpoint config after binding a runtime device.

    user_device_id must be the ordinal passed to torch.npu.set_device, not
    the vLLM local rank. Endpoint filenames use host physical device IDs.
    """
    if kv_transfer_config is None:
        return

    extra_config = kv_transfer_config.kv_connector_extra_config or {}
    local_comm_res_path = extra_config.get("ascend_local_comm_res_path")
    if not local_comm_res_path:
        return

    # Import lazily: the platform module also imports utils.
    from vllm.platforms import current_platform

    npu_id = current_platform.visible_device_id_to_physical_device_id(user_device_id)
    local_comm_res_file = os.path.join(local_comm_res_path, f"ub_endpoint_npu_{npu_id}.json")
    try:
        with open(local_comm_res_file) as f:
            data = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Endpoint config file not found: {local_comm_res_file}. "
            "Please set ascend_local_comm_res_path in kv_connector_extra_config "
            "to a directory containing ub_endpoint_npu_*.json endpoint configuration files."
        )
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse endpoint config file: {local_comm_res_file}") from e

    os.environ["ASCEND_LOCAL_COMM_RES"] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))


@functools.cache
@torch._dynamo.disable
def vllm_version_is(target_vllm_version: str):
    if envs_ascend.VLLM_VERSION is not None:
        vllm_version = envs_ascend.VLLM_VERSION
    else:
        import vllm

        vllm_version = vllm.__version__
    try:
        # Strip any PEP 440 local version segment (e.g. "0.30.0+empty" built
        # with VLLM_TARGET_DEVICE=empty): it is a build artifact and must not
        # change the version identity for `vllm_version_is` comparisons.
        parsed = Version(vllm_version)
        return Version(parsed.public) == Version(target_vllm_version)
    except InvalidVersion:
        raise ValueError(
            f"Invalid vllm version {vllm_version} found. A dev version of vllm "
            "is installed probably. Set the environment variable VLLM_VERSION "
            "to control it by hand. And please make sure the value follows the "
            "format of x.y.z."
        )


def speculator_uses_target_hidden_states(config: SpeculativeConfig) -> bool:
    return config.uses_target_hidden_states


def get_mamba_cache_mode(cache_config: CacheConfig) -> str:
    """Expose the legacy mode to Ascend layout consumers."""
    return "align" if cache_config.enable_prefix_caching else "none"


def get_kv_cache_tensor_layers(kv_cache_tensor) -> list[str]:
    """Layer names covered by a KVCacheTensor.

    vLLM #51718 renamed the `shared_by` field to `layers` and introduced a
    required `layer_stride` on vLLM main. Gate by release vs main lane.
    """
    return kv_cache_tensor.layers


def get_max_hidden_layers(hf_config) -> int:
    cfg_dict = hf_config.to_dict()
    layer_counts = []

    def _rec_find(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "num_hidden_layers" and isinstance(v, int):
                    layer_counts.append(v)
                else:
                    _rec_find(v)

    _rec_find(cfg_dict)
    if not layer_counts:
        raise ValueError("Not found num_hidden_layers in model config.")
    return max(layer_counts)


# Update cudagraph capture sizes for vllm config
def update_cudagraph_capture_sizes(vllm_config: VllmConfig, cudagraph_capture_sizes: list[int]):
    valid_max_size = cudagraph_capture_sizes[-1] if cudagraph_capture_sizes else 0
    if (
        vllm_config.compilation_config.max_cudagraph_capture_size is not None
        and vllm_config.compilation_config.max_cudagraph_capture_size != valid_max_size
    ):
        if vllm_config.compilation_config.cudagraph_capture_sizes is not None:
            raise ValueError(
                "customized max_cudagraph_capture_size"
                f"(={vllm_config.compilation_config.max_cudagraph_capture_size}) "
                "should be consistent with the max value of "
                f"cudagraph_capture_sizes(={valid_max_size})"
            )
        logger.warning(
            "Truncating max_cudagraph_capture_size. "
            "original_size=%d, truncated_size=%d. "
            "The max_cudagraph_capture_size does not match the max value of cudagraph_capture_sizes. "
            "Please check the compilation_config for consistency.",
            vllm_config.compilation_config.max_cudagraph_capture_size,
            valid_max_size,
        )

    vllm_config.compilation_config.max_cudagraph_capture_size = valid_max_size

    if vllm_config.compilation_config.cudagraph_capture_sizes is not None and len(cudagraph_capture_sizes) < len(
        vllm_config.compilation_config.cudagraph_capture_sizes
    ):
        logger.warning(
            "cudagraph_capture_sizes specified in compilation_config is overridden. "
            "compilation_config_sizes=%s, overridden_sizes=%s. "
            "The sizes are adjusted based on model configuration and resource constraints.",
            vllm_config.compilation_config.cudagraph_capture_sizes,
            cudagraph_capture_sizes,
        )
    vllm_config.compilation_config.cudagraph_capture_sizes = cudagraph_capture_sizes
    vllm_config.compilation_config.post_init_cudagraph_sizes()


# TODO(wxy): Move to ops module
def dispose_tensor(x: torch.Tensor):
    x.set_(torch.empty((0,), device=x.device, dtype=x.dtype))


def register_ascend_customop(vllm_config: VllmConfig | None = None):
    """Register Ascend CustomOP

    NOTE: if the register branch requires model type, please use `vllm.config.get_current_vllm_config`,
    and ensure this will execute after model config is initilazed.
    """
    global _ASCEND_CUSTOMOP_IS_REIGISTERED
    if _ASCEND_CUSTOMOP_IS_REIGISTERED:
        return
    from vllm.model_executor.custom_op import CustomOp

    from vllm_ascend.ops.activation import (
        AscendQuickGELU,
        AscendSiluAndMul,
        AscendSiluAndMulWithClamp,
        AscendSwigluStepAndMul,
    )
    from vllm_ascend.ops.bailing_moe_linear_attn import AscendBailingMoELinearAttention
    from vllm_ascend.ops.conv import AscendConv3dLayer
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear
    from vllm_ascend.ops.fused_moe.pluggable import (
        AscendGptOssRoutedExperts,
        AscendSubstitutedRoutedExperts,
        AscendTransformersMoERunner,
        AscendTransformersRoutedExperts,
    )
    from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
    from vllm_ascend.ops.fused_moe.router.pluggable import (
        AscendBiasRouter,
        AscendCustomRouter,
        AscendGroupedRouter,
        AscendSimulatorRouter,
        AscendTopKRouter,
        AscendZeroExpertRouter,
    )
    from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm, AscendRMSNorm, AscendRMSNormGated
    from vllm_ascend.ops.linear import (
        AscendColumnParallelLinear,
        AscendMergedColumnParallelLinear,
        AscendQKVParallelLinear,
        AscendReplicatedLinear,
        AscendRowParallelLinear,
    )
    from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention
    from vllm_ascend.ops.mm_encoder_attention import AscendMMEncoderAttention
    from vllm_ascend.ops.qwen2_decoder import AscendCustomQwen2Decoder
    from vllm_ascend.ops.rel_pos_attention import AscendRelPosAttention
    from vllm_ascend.ops.rotary_embedding import (
        AscendApplyRotaryEmb,
        AscendDeepseekScalingRotaryEmbedding,
        AscendGemma4RotaryEmbedding,
        AscendMRotaryEmbedding,
        AscendRotaryEmbedding,
        AscendYaRNRotaryEmbedding,
    )
    from vllm_ascend.ops.transformers_rms_norm import AscendTPAwareRMSNorm
    from vllm_ascend.ops.vocab_parallel_embedding import (
        AscendLogitsProcessor,
        AscendParallelLMHead,
        AscendVocabParallelEmbedding,
    )

    global REGISTERED_ASCEND_OPS
    REGISTERED_ASCEND_OPS = {
        "QuickGELU": AscendQuickGELU,
        "SiluAndMul": AscendSiluAndMul,
        "SiluAndMulWithClamp": AscendSiluAndMulWithClamp,
        "SwigluStepAndMul": AscendSwigluStepAndMul,
        "RotaryEmbedding": AscendRotaryEmbedding,
        "Gemma4RotaryEmbedding": AscendGemma4RotaryEmbedding,
        "MRotaryEmbedding": AscendMRotaryEmbedding,
        "ColumnParallelLinear": AscendColumnParallelLinear,
        "RowParallelLinear": AscendRowParallelLinear,
        "YaRNScalingRotaryEmbedding": AscendYaRNRotaryEmbedding,
        "MergedColumnParallelLinear": AscendMergedColumnParallelLinear,
        "QKVParallelLinear": AscendQKVParallelLinear,
        "ReplicatedLinear": AscendReplicatedLinear,
        "DeepseekScalingRotaryEmbedding": AscendDeepseekScalingRotaryEmbedding,
        "VocabParallelEmbedding": AscendVocabParallelEmbedding,
        "ParallelLMHead": AscendParallelLMHead,
        "LogitsProcessor": AscendLogitsProcessor,
        "RMSNorm": AscendRMSNorm,
        "TPAwareRMSNorm": AscendTPAwareRMSNorm,
        "GemmaRMSNorm": AscendGemmaRMSNorm,
        "MultiHeadLatentAttentionWrapper": AscendMultiHeadLatentAttention,
        "MMEncoderAttention": AscendMMEncoderAttention,
        "ApplyRotaryEmb": AscendApplyRotaryEmb,
        "RMSNormGated": AscendRMSNormGated,
        "Conv3dLayer": AscendConv3dLayer,
        "RelPosAttention": AscendRelPosAttention,
        "CustomQwen2Decoder": AscendCustomQwen2Decoder,
        "BailingMoELinearAttention": AscendBailingMoELinearAttention,
        "MoERunner": AscendMoERunner,
        "RoutedExperts": AscendRoutedExperts,
        "GptOssRoutedExperts": AscendGptOssRoutedExperts,
        "SubstitutedRoutedExperts": AscendSubstitutedRoutedExperts,
        "TransformersRoutedExperts": AscendTransformersRoutedExperts,
        "TransformersMoERunner": AscendTransformersMoERunner,
        "FusedTopKRouter": AscendTopKRouter,
        "GroupedTopKRouter": AscendGroupedRouter,
        "FusedTopKBiasRouter": AscendBiasRouter,
        "CustomRoutingRouter": AscendCustomRouter,
        "RoutingSimulatorRouter": AscendSimulatorRouter,
        "ZeroExpertRouter": AscendZeroExpertRouter,
        "GateLinear": AscendGateLinear,
    }
    from vllm_ascend.ops.kimi_mla import AscendKimiK3MultiHeadLatentAttention

    REGISTERED_ASCEND_OPS["KimiK3MultiHeadLatentAttentionWrapper"] = AscendKimiK3MultiHeadLatentAttention

    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        except AssertionError:
            vllm_config = None

    # Override selected ops when the compatibility implementations are required.
    if get_current_hardware_profile().supports(HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS):
        from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
        from vllm_ascend._310p.fused_moe.fused_moe import AscendMoERunner310, AscendRoutedExperts310
        from vllm_ascend._310p.fused_moe.pluggable_router import (
            AscendBiasRouter310,
            AscendGroupedRouter310,
            AscendTopKRouter310,
        )
        from vllm_ascend._310p.ops.activation import AscendSiluAndMul310
        from vllm_ascend._310p.ops.conv import AscendConv3dLayer310
        from vllm_ascend._310p.ops.layernorm import (
            AscendGemmaRMSNorm310,
            AscendRMSNorm310,
            AscendRMSNormGated310,
        )
        from vllm_ascend._310p.ops.mm_encoder_attention import AscendMMEncoderAttention310
        from vllm_ascend._310p.ops.rotary_embedding import AscendMRotaryEmbedding310, AscendRotaryEmbedding310
        from vllm_ascend._310p.ops.transformers_rms_norm import AscendTPAwareRMSNorm310
        from vllm_ascend._310p.ops.vocab_parallel_embedding import (
            AscendParallelLMHead310,
            AscendVocabParallelEmbedding310,
        )

        REGISTERED_ASCEND_OPS.update(
            {
                "SiluAndMul": AscendSiluAndMul310,
                "RotaryEmbedding": AscendRotaryEmbedding310,
                "RMSNorm": AscendRMSNorm310,
                "TPAwareRMSNorm": AscendTPAwareRMSNorm310,
                "GemmaRMSNorm": AscendGemmaRMSNorm310,
                "RMSNormGated": AscendRMSNormGated310,
                "ParallelLMHead": AscendParallelLMHead310,
                "VocabParallelEmbedding": AscendVocabParallelEmbedding310,
                "MMEncoderAttention": AscendMMEncoderAttention310,
                "Conv3dLayer": AscendConv3dLayer310,
                "GatedDeltaNetAttention": AscendGatedDeltaNetAttention310,
                "MRotaryEmbedding": AscendMRotaryEmbedding310,
                "MoERunner": AscendMoERunner310,
                "RoutedExperts": AscendRoutedExperts310,
                "FusedTopKRouter": AscendTopKRouter310,
                "GroupedTopKRouter": AscendGroupedRouter310,
                "FusedTopKBiasRouter": AscendBiasRouter310,
            }
        )
    else:
        from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention

        REGISTERED_ASCEND_OPS["GatedDeltaNetAttention"] = AscendGatedDeltaNetAttention

        # Bailing KDA imports fla_npu, which is optional on 310P.
        # vLLM 0.36.0 predates the Bailing KDA interface introduced in vllm#75175.
        if not vllm_version_is("0.36.0"):
            from vllm_ascend.ops.bailing_moe_v3_kda import AscendBailingMoeV3KimiDeltaAttention

            REGISTERED_ASCEND_OPS["BailingMoeV3KimiDeltaAttention"] = AscendBailingMoeV3KimiDeltaAttention

    for name, op_cls in REGISTERED_ASCEND_OPS.items():
        registered_cls = CustomOp.register_oot(_decorated_op_cls=op_cls, name=name)
        if name == "TPAwareRMSNorm":
            # Lookup uses the class name, while custom_ops uses the upstream RMSNorm switch.
            registered_cls.name = "rms_norm"

    # NOTE: Keep this at last to ensure all custom actions are registered
    _ASCEND_CUSTOMOP_IS_REIGISTERED = True


def register_ascend_fla_customop():
    """Resolve the FLA subclass after selecting a device, before model loading.

    Registration happens once inside the imported module, under Python's
    module import lock. Repeated calls keep the same class and registry key.
    """
    # Separate this from general registration to avoid FLA initializing an NPU
    # context during plugin discovery in the API process.
    # TODO: Merge back into register_ascend_customop once supported vLLM FLA or
    # Triton Ascend versions fix import-time NPU initialization.
    from vllm_ascend.ops.fused_rms_norm_gated import AscendFusedRMSNormGated

    REGISTERED_ASCEND_OPS["FusedRMSNormGated"] = AscendFusedRMSNormGated
    return AscendFusedRMSNormGated


def lmhead_tp_enable() -> bool:
    return get_ascend_config().finegrained_tp_config.lmhead_tensor_parallel_size > 1


def requires_lmhead_dp_sync(vllm_config: VllmConfig) -> bool:
    """V2 reduced LMHead padding requires real, synchronized DP token buckets."""
    # TODO: Merge the requires_lmhead_dp_sync interface into
    # should_skip_allreduce_across_dp_group in a future refactor.
    return vllm_config.parallel_config.decode_context_parallel_size == 1 and lmhead_tp_enable()


def lmhead_tp_max_num_logits(max_num_reqs: int, logits_rows_per_req: int) -> int:
    """Row capacity every rank of the lmhead-TP group must agree on;
    cross-rank drift desyncs the collectives and hangs."""
    return max_num_reqs * logits_rows_per_req


def lmhead_tp_pad_rows(rows: torch.Tensor, capacity: int, formula: str) -> torch.Tensor:
    """Zero-pad the leading dim of ``rows`` up to ``capacity`` — the one pad
    primitive both head paths share; for 1-D indices the zero padding is the
    safe row-0 gather index, overrun fails fast with ``formula`` named."""
    num_rows = rows.shape[0]
    if num_rows > capacity:
        raise ValueError(
            f"lmhead TP rows ({num_rows}) exceed the group-agreed capacity "
            f"({capacity} = {formula}); the capacity formula no longer matches "
            "upstream logits production."
        )
    if num_rows == capacity:
        return rows
    padding = (0, 0, 0, capacity - num_rows) if rows.dim() == 2 else (0, capacity - num_rows)
    return torch.nn.functional.pad(rows, padding)


def embedding_tp_enable() -> bool:
    return get_ascend_config().finegrained_tp_config.embedding_tensor_parallel_size > 1


def oproj_tp_enable() -> bool:
    return get_ascend_config().finegrained_tp_config.oproj_tensor_parallel_size > 1


def shared_expert_tp_enable() -> bool:
    return get_ascend_config().finegrained_tp_config.shared_expert_tensor_parallel_size > 1


def mlp_tp_enable() -> bool:
    return get_ascend_config().finegrained_tp_config.mlp_tensor_parallel_size > 1


def enable_sp(vllm_config=None) -> bool:
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        except AssertionError:
            vllm_config = None

    if vllm_config is None:
        return False

    if bool(vllm_config.parallel_config.use_sequence_parallel_moe):
        return True

    # Dense-family sequence parallelism: the predicate is owned by the
    # Qwen3.5 patch (vllm_ascend.patch.worker.patch_qwen3_5). The lazy import
    # keeps this module free of the patch module's import-time monkey
    # patches. Mirror the STANDARD_WORKER_PATCHES gate from
    # patch/worker/__init__.py: patch_qwen3_5 imports vllm_ascend.attention.gdn
    # (fla_npu) at module level, which 310P runners do not install, so
    # devices excluded from the standard worker patch bundle must not
    # import it from here either.
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
        return False

    from vllm_ascend.patch.worker.patch_qwen3_5 import enable_dense_sp

    return enable_dense_sp(vllm_config)


def pad_num_tokens(
    num_tokens: int,
    vllm_config: VllmConfig,
    enable_shared_expert_dp: bool = False,
) -> int:
    """Pad TP-shared token rows to the tensor-parallel world size."""
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    if tp_size <= 1 or not (enable_sp(vllm_config) or enable_shared_expert_dp):
        return num_tokens
    return (num_tokens + tp_size - 1) // tp_size * tp_size


def pad_sequence_parallel_tokens(hidden_states: torch.Tensor) -> torch.Tensor:
    """Pad the token dim of ``hidden_states`` up to the TP size.

    Always call pad(), even with zero padding, to avoid specializing the
    padding branch during tracing.
    """
    from vllm.distributed import get_tensor_model_parallel_world_size

    tp_size = get_tensor_model_parallel_world_size()
    padding = (-hidden_states.shape[0]) % tp_size
    pad = (0, 0) * (hidden_states.ndim - 1) + (0, padding)
    return torch.nn.functional.pad(hidden_states, pad)


# TODO remove it after vllm has this func
def shared_expert_dp_enabled() -> bool:
    return get_ascend_config().enable_shared_expert_dp


def is_score_encoder_cache_manager(vllm_config: VllmConfig) -> bool:
    from vllm_ascend.ec_manager.score_ec_manager import ScoreEncoderCacheManager

    return vllm_config.ec_manager_config.get_encoder_cache_manager_obj() is ScoreEncoderCacheManager


def requires_per_route_post_gemm2(vllm_config: VllmConfig, is_draft_model: bool) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    if is_draft_model:
        speculative_config = getattr(vllm_config, "speculative_config", None)
        model_config = getattr(speculative_config, "draft_model_config", None) or model_config
    if model_config is None or getattr(model_config, "hf_config", None) is None:
        return False

    required = getattr(model_config, "_ascend_requires_per_route_post_gemm2", None)
    if required is None:
        from vllm.model_executor.model_loader.utils import get_model_cls

        # Resolve the declaration for each model once, including when weight
        # preparation needs it before the first forward.
        required = getattr(get_model_cls(model_config), "requires_per_route_post_gemm2", False)
        model_config._ascend_requires_per_route_post_gemm2 = required
    return required


def is_moe_model(vllm_config: VllmConfig):
    """Checks if the model is a MoE model by config"""
    global _IS_MOE_MODEL
    if _IS_MOE_MODEL is None:
        model_configs = vllm_config.model_config.hf_text_config.to_dict()
        _IS_MOE_MODEL = _is_contain_expert(model_configs)
    return _IS_MOE_MODEL


def is_drafter_moe_model(vllm_config: VllmConfig):
    """Checks if the drafter model is a MoE model by config"""
    global _IS_DRAFTER_MOE_MODEL
    if _IS_DRAFTER_MOE_MODEL is None:
        speculative_config = vllm_config.speculative_config
        if speculative_config.method == "extract_hidden_states":
            # The extract_hidden_states drafter is a cache-only attention layer
            # (never MoE), but its hf_config is copied from the possibly-MoE
            # target, so the expert-key scan below would misclassify it. Skip
            # the scan to keep the drafter DP sync free of a spurious
            # all_reduce that idle DP ranks never match.
            _IS_DRAFTER_MOE_MODEL = False
            return _IS_DRAFTER_MOE_MODEL
        model_configs = speculative_config.draft_model_config.hf_text_config.to_dict()
        _IS_DRAFTER_MOE_MODEL = _is_contain_expert(model_configs)
        if not model_configs or not model_configs.get("architectures"):
            return _IS_DRAFTER_MOE_MODEL
        if "Eagle3DeepseekV2ForCausalLM" in model_configs["architectures"]:
            _IS_DRAFTER_MOE_MODEL = False
        if "Step3p5MTP" in model_configs["architectures"]:
            _IS_DRAFTER_MOE_MODEL = False
    return _IS_DRAFTER_MOE_MODEL


def _is_contain_expert(config: Any):
    if isinstance(config, dict):
        for k, v in config.items():
            if "expert" in str(k):
                return True
            if _is_contain_expert(v):
                return True
    return False


def is_vl_model(vllm_config: VllmConfig = None):
    """Checks if the model is a VL model by config.

    Uses the same criterion as vllm itself (model_config.py): a model is
    multimodal when its top-level hf_config differs from its hf_text_config
    (i.e. there is a separate vision sub-config).  The legacy key-name checks
    are kept as fallbacks for configs that override get_text_config() to return
    self (rare but possible).
    """
    global _IS_VL_MODEL
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    if _IS_VL_MODEL is None and vllm_config and vllm_config.model_config:
        model_config = vllm_config.model_config
        # Primary: vllm's own VL detection — hf_config is the top-level
        # (multimodal) config; hf_text_config is the language-model sub-config.
        # They are the same object for pure-text models.
        if model_config.hf_config is not model_config.hf_text_config:
            _IS_VL_MODEL = True
        else:
            # Fallback: check well-known config keys
            hf_config = model_config.hf_config.to_dict()
            if "thinker_config" in hf_config or "vision_config" in hf_config:
                _IS_VL_MODEL = True
            else:
                _IS_VL_MODEL = False
    return _IS_VL_MODEL


def has_rope(vllm_config: VllmConfig):
    """Checks if the model uses rope."""
    global _HAS_ROPE
    if _HAS_ROPE is None and vllm_config and vllm_config.model_config:
        hf_config = vllm_config.model_config.hf_text_config.to_dict()
        _HAS_ROPE = "rope_parameters" in hf_config
    return _HAS_ROPE


_SUPER_KERNEL_SCOPE_ACTIVE: ContextVar[bool] = ContextVar("super_kernel_scope_active", default=False)


@contextmanager
def super_kernel_scope(scope: str | None, enabled: bool):
    # Only emit exclusions inside a named SuperKernel capture scope.
    if not enabled or (scope is None and not _SUPER_KERNEL_SCOPE_ACTIVE.get()):
        yield
        return

    torch.npu.super_kernel_scope_begin(scope)
    token = _SUPER_KERNEL_SCOPE_ACTIVE.set(scope is not None)
    try:
        yield
    finally:
        _SUPER_KERNEL_SCOPE_ACTIVE.reset(token)
        torch.npu.super_kernel_scope_end(scope)


def weak_ref_tensor(tensor: Any) -> Any:
    """
    Create a weak reference to a tensor.
    The new tensor will share the same data as the original tensor,
    but will not keep the original tensor alive.
    """
    if isinstance(tensor, torch.Tensor) and tensor.device.type == "npu":
        return torch_npu._C._weak_ref_tensor(tensor)
    else:
        return tensor


def weak_ref_tensors(tensors: Any) -> Any:
    """
    Recursively replace tensors with weak references while preserving containers
    and non-tensor values.

    This function should be used in the following scenario:
    When a tensor is created during graph capture, and it's held by a method
    that's not part of the graph, we don't really need to store it, but we
    **do need** its buffer pointer. If we don't handle this, it cannot
    be garbage collected, leading to a memory leak. To avoid this,
    we should create a weak reference to the tensor.
    """
    if isinstance(tensors, torch.Tensor):
        return weak_ref_tensor(tensors)
    if isinstance(tensors, list):
        return [weak_ref_tensors(tensor) for tensor in tensors]
    if isinstance(tensors, tuple):
        return tuple(weak_ref_tensors(tensor) for tensor in tensors)
    if isinstance(tensors, dict):
        return {key: weak_ref_tensors(tensor) for key, tensor in tensors.items()}
    if isinstance(tensors, IntermediateTensors):
        return IntermediateTensors(weak_ref_tensors(tensors.tensors))
    return tensors


def npu_stream_switch(target_stream: torch.npu.Stream, *, enabled: bool = True):
    """
    Switch to the target stream if enabled is True.
    Otherwise, do nothing.
    """
    if not enabled:
        return nullcontext()
    assert target_stream is not None
    return torch.npu.stream(target_stream)


def create_hccl_pg_options(group_name: str):
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    hccl_config = get_hccl_config_for_pg_options(group_name) or {}
    hccl_config["group_name"] = group_name
    options.hccl_config = hccl_config
    return options


def get_hccl_config_for_pg_options(group_name: str) -> dict | None:
    """
    Get HCCL process group options for the given communication group name.

    Args:
        group_name: Name of the communication group

    Returns:
        HCCL pg_options or None for mc2 group
    """
    # FIXME: Current mc2 operators only perform communication space partitioning
    # based on HCCL_BUFFSIZE configuration. Using pg_options with mc2 group would
    # result in memory misalignment problems.
    if group_name and "mc2" in group_name:
        return None
    if group_name == SLEEP_LIFECYCLE_ANCHOR_GROUP_NAME:
        return {"hccl_buffer_size": SLEEP_LIFECYCLE_ANCHOR_BUFFER_SIZE}
    hccl_config_map = {
        "dp": {"hccl_buffer_size": calculate_dp_buffer_size()},
    }
    return hccl_config_map.get(group_name, get_default_buffer_config())


def get_default_buffer_config() -> dict:
    return {"hccl_buffer_size": _DEFAULT_BUFFER_SIZE}


def calculate_dp_buffer_size() -> int:
    """
    formula of dp buffer size:
    dp_size + 1 (flags: with_prefill)
    """
    from vllm.config import get_current_vllm_config

    vllm_config = get_current_vllm_config()
    dp_size = vllm_config.parallel_config.data_parallel_size
    int32_size = torch.iinfo(torch.int32).bits // 8
    dp_buffer_size = math.ceil((dp_size + 1) * int32_size / (1024 * 1024))
    return max(dp_buffer_size, _MIN_DP_BUFFER_SIZE)


def is_pd_decode_recompute_scheduler_enabled(vllm_config: VllmConfig | None = None) -> bool:
    """True on PD-disaggregated decode nodes with recompute_scheduler_enable.

    After KV recv, RecomputeScheduler sets num_computed_tokens to N-1 so the
    decode node recomputes the last prompt token before MTP decode. Worker
    metadata must not treat that step as prefill.
    """
    try:
        if vllm_config is None:
            # No caller-provided config: fall back to the upstream runtime
            # context (non-raising). Previously this used the reach-through
            # `get_ascend_config().vllm_config` as a second fallback, but
            # vllm_config is no longer a member of AscendConfig (Plan B).
            # get_current_vllm_config_or_none returns None outside an engine
            # context — which is the exact case where the old fallback also
            # could not supply a usable runtime config, so `vllm_config is None`
            # below handles it identically.
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return False
        kv_cfg = vllm_config.kv_transfer_config
        if kv_cfg is None or not kv_cfg.is_kv_consumer or kv_cfg.is_kv_producer:
            return False
        return get_ascend_config().scheduler_config.recompute_scheduler_enable
    except (RuntimeError, AttributeError):
        return False


def _compute_potential_max_tokens(vllm_config) -> int:
    """Maximal decode token count, pure arithmetic over config.

    The formula lives in exactly one place; it is evaluated once via
    set_potential_max_tokens (worker initialization) and then reused everywhere
    via get_potential_max_tokens. Cheap (no select_moe_comm_method).
    """
    compilation_config = vllm_config.compilation_config
    scheduler_config = vllm_config.scheduler_config
    from vllm_ascend.attention.tree_attention.common_tree import max_decode_width

    uniform_decode_query_len = max_decode_width(vllm_config)

    # Use max cudagraph capture size if available, otherwise the maximal uniform
    # decode token count.
    if compilation_config.cudagraph_capture_sizes:
        potential_max_tokens = max(
            compilation_config.max_cudagraph_capture_size,
            min(
                scheduler_config.max_num_batched_tokens,
                scheduler_config.max_num_seqs * uniform_decode_query_len,
            ),
        )
        if potential_max_tokens != compilation_config.max_cudagraph_capture_size:
            logger.warning_once(
                "The max_cudagraph_capture_size (%d) is smaller than the potential max tokens required for "
                "decode (%d). This may lead to suboptimal performance. Consider adjusting "
                "max_cudagraph_capture_size or scheduler_config (max_num_batched_tokens or max_num_seqs) "
                "to ensure max_cudagraph_capture_size can accommodate the decode workload. For more details, "
                "see the issue #8240(https://github.com/vllm-project/vllm-ascend/issues/8240).",
                compilation_config.max_cudagraph_capture_size,
                potential_max_tokens,
            )
    else:
        potential_max_tokens = min(scheduler_config.max_num_seqs * uniform_decode_query_len, 512)
    return potential_max_tokens


# potential_max_tokens is computed once during worker initialization and reused by
# both the skip-allreduce decision and the o_proj static-exchange buffer sizing, so
# neither path recomputes it.
_potential_max_tokens: int | None = None


def set_potential_max_tokens(vllm_config) -> None:
    """Compute and cache potential_max_tokens once during worker initialization."""
    global _potential_max_tokens
    if _potential_max_tokens is not None:
        return
    _potential_max_tokens = _compute_potential_max_tokens(vllm_config)


def get_potential_max_tokens() -> int:
    # Set in NPUWorker.__init__ before the model runner is constructed.
    assert _potential_max_tokens is not None
    return _potential_max_tokens


def is_decoder_append_prefill_scheduler(scheduler_cls: str | type | None) -> bool:
    if isinstance(scheduler_cls, type):
        scheduler_cls = f"{scheduler_cls.__module__}.{scheduler_cls.__name__}"
    return scheduler_cls in {
        "vllm_ascend.core.decoder_append_prefill_scheduler.DecoderAppendPrefillScheduler",
        "vllm_ascend.core.decoder_append_prefill_scheduler.AsyncDecoderAppendPrefillScheduler",
        "vllm_ascend.core.decoder_append_prefill_scheduler.DecoderAppendPrefillRecomputeScheduler",
        "vllm_ascend.core.decoder_append_prefill_scheduler.AsyncDecoderAppendPrefillRecomputeScheduler",
    }


def requires_collective_draft_step(vllm_config: VllmConfig) -> bool:
    """Whether skipping draft execution on one DP rank can deadlock peers."""
    spec = vllm_config.speculative_config
    if spec is None or spec.draft_model_config is None:
        return False
    parallel = vllm_config.parallel_config
    if parallel.data_parallel_size <= 1:
        return False
    if parallel.enable_expert_parallel and is_drafter_moe_model(vllm_config):
        return True
    return spec.method == "dfly" and embedding_tp_enable()


def should_skip_allreduce_across_dp_group(
    vllm_config: VllmConfig, is_draft_model: bool = False, *, require_fused_mc2_for_decode: bool = False
) -> bool:
    """Decide whether to skip the all-reduce across the DP group.

    ``is_draft_model`` selects the model whose MoE communication policy is
    queried: False for the target, True for the drafter. Require FUSED_MC2
    for decode when ordinary MC2 could fall back to ALLTOALL on a busier rank.

    Skipping is applicable for dense models and for MoE models only on ranks
    that act as KV consumers. We skip the DP all-reduce when either:
    - Prefill and decode both use MC2 (or FUSED_MC2) with a shared graph mode, or
    - Decode uses MC2 (or FUSED_MC2) and Recompute runs without decoder append-prefill.

    Skipping means each rank may have a different number of tokens, so MC2 needs
    a non-zero global_bs and must NOT receive mc2_mask.

    Returns False when hierarchy comm is enabled because hierarchy requires
    global_bs=0 (uniform tokens), which is incompatible with skipping allreduce.
    MegaMoE profiles that require uniform batches also keep DP synchronization
    for the target and drafter, with or without shared-expert fusion.
    FT-enabled MoE consumers also retain coordination across recovery batches.

    Recomputed per call (no memoization): potential_max_tokens is a set/get global
    computed once in init, and select_moe_comm_method is just config lookups, so
    this is cheap and avoids id-reuse / stale-cache / init-ordering hazards.
    """
    ascend_config = get_ascend_config()
    if ascend_config.get_mc2_comm_alg() == "hierarchy":
        return False

    # Check the worker's active MegaMoE setting before the dense drafter fast path.
    # Requiring enable_fused_mc2 prevents downgraded or non-MegaMoE configs from
    # inheriting a stale package-presence probe.
    if (
        get_current_hardware_profile().megamoe_requires_dp_sync
        and getattr(ascend_config, "enable_fused_mc2", False)
        and is_mega_moe_supported()
    ):
        return False

    # For dense models, since we don't actually need dp communication, we simply skip it.
    # This usually happens when main model is moe while eagle draft model is dense.
    is_context_moe_model = is_drafter_moe_model(vllm_config) if is_draft_model else is_moe_model(vllm_config)
    if not is_context_moe_model:
        return True
    if getattr(ascend_config.finegrained_tp_config, "qkv_iproj_tensor_parallel_size", 1) > 1:
        # MoE target/draft QKV exchanges need a uniform capacity. Dense
        # drafters returned above and do not execute these projections.
        return False
    # Projection collectives belong to the target's execution plan. A dense
    # drafter does not run them and must retain its rank-local K=0 fast path.
    if not is_draft_model and ascend_config.finegrained_tp_config.requires_graph(vllm_config):
        return False

    # Only applicable to MoE models on KV consumer ranks.
    is_kv_consumer = vllm_config.kv_transfer_config is not None and vllm_config.kv_transfer_config.is_kv_consumer
    if not is_kv_consumer:
        return False

    # Recovery can mix prefill/recompute and dummy batches across MoE DP ranks.
    # Keep their graph and communication choices coordinated for every FT policy.
    if getattr(getattr(vllm_config, "parallel_config", None), "enable_fault_tolerance", False):
        return False

    from vllm_ascend.ascend_forward_context import select_draft_moe_comm_routes, select_moe_comm_method
    from vllm_ascend.ops.fused_moe.moe_comm_method import MoECommType

    mc2_methods = {MoECommType.MC2, MoECommType.FUSED_MC2}

    def needs_mc2(n: int, methods: set[MoECommType]) -> bool:
        if is_draft_model:
            default_route, layer_routes = select_draft_moe_comm_routes(n, vllm_config)
            return all(route in methods for route in (layer_routes.values() if layer_routes else (default_route,)))
        return select_moe_comm_method(n, vllm_config) in methods

    scheduler_config = vllm_config.scheduler_config
    # potential_max_tokens is read from the set/get global (computed once in init).
    # if mc2 is used in decode max potential tokens case, we can skip allreduce in decode only case.
    decode_can_skip = needs_mc2(
        get_potential_max_tokens(), {MoECommType.FUSED_MC2} if require_fused_mc2_for_decode else mc2_methods
    )
    # For prefill, use the scheduler's max_num_batched_tokens for a single batch.
    # if mc2 is used in prefill max potential tokens case and prefill and decode have the same cudagraph mode,
    # we can skip allreduce in chunked prefill case.
    prefill_must_use_mc2 = needs_mc2(scheduler_config.max_num_batched_tokens, mc2_methods)
    uniform_cudagraph_mode = not vllm_config.compilation_config.cudagraph_mode.separate_routine()
    chunked_prefill_can_skip = prefill_must_use_mc2 and uniform_cudagraph_mode
    # Append-prefill can put a long local prefill on one EP rank while a peer
    # runs a dummy decode. Recompute alone cannot guarantee matching collectives.
    recompute_decode_only = (
        ascend_config.scheduler_config.recompute_scheduler_enable
        and not getattr(ascend_config.scheduler_config, "decoder_append_prefill_enable", False)
        and not is_decoder_append_prefill_scheduler(getattr(scheduler_config, "scheduler_cls", None))
    )
    return decode_can_skip and (chunked_prefill_can_skip or recompute_decode_only)


def has_layer_idx(model_instance: torch.nn.Module) -> bool:
    if model_instance is None:
        return False
    return hasattr(model_instance, "model") and hasattr(model_instance.model, "start_layer")


# Enabled with ``--kv-cache-dtype mxfp8``, like the other Ascend C8 KV cache
# flavors. The ModelSlim checkpoint recipe (fa_v.scale weights) is loaded when
# present; it is not the switch.
C8_MXFP_KV_CACHE_DTYPE = "mxfp8"


def is_c8_mxfp_kv_quant(vllm_config: VllmConfig) -> bool:
    # Tolerate partially constructed configs (e.g. SimpleNamespace in tests):
    # a missing cache_config means the mxfp8 KV cache dtype is not enabled.
    cache_config = getattr(vllm_config, "cache_config", None)
    return cache_config is not None and cache_config.cache_dtype == C8_MXFP_KV_CACHE_DTYPE


def is_qfa_int8_kv_quant(vllm_config: VllmConfig | None) -> bool:
    """Weight-driven: the ModelSlim config detects QK_INT8_DYNAMIC_V_INT8.

    Combines the ``--kv-cache-dtype int8`` switch (checked from the
    parameter, not the global config context) with the checkpoint's
    per-layer quant_type declaration.
    """
    if vllm_config is None:
        return False
    # Tolerate partially constructed configs (e.g. SimpleNamespace in
    # upstream tests): a missing cache_config or cache_dtype means the
    # QFA INT8 scheme is not enabled.
    cache_config = getattr(vllm_config, "cache_config", None)
    if getattr(cache_config, "cache_dtype", None) != "int8":
        return False
    quant_config = getattr(vllm_config, "quant_config", None)
    return bool(getattr(quant_config, "enable_qfa_int8_quant", False))


# HIF8 C8 for sparse-attention MLA models (e.g. GLM-5.3-Flash): both the latent
# KV cache and the absorbed query are quantized to HIF8 with per-tensor scales (Ascend
# 950PR/950DT). Enabled with ``--kv-cache-dtype hif8``; the ModelSlim
# ``QK_HIF8_PER_TENSOR`` recipe (fa_q/fa_k scale) must be present.
HIF8_C8_KV_CACHE_DTYPE = "hif8"


def is_hif8_c8_kv_quant(vllm_config: VllmConfig) -> bool:
    # Tolerate partially constructed configs (e.g. SimpleNamespace in tests):
    # a missing cache_config means the hif8 KV cache dtype is not enabled.
    cache_config = getattr(vllm_config, "cache_config", None)
    return cache_config is not None and cache_config.cache_dtype == HIF8_C8_KV_CACHE_DTYPE


def refresh_block_size(vllm_config):
    """
    Refresh the block size in cache config.
    """
    cache_config = vllm_config.cache_config
    scheduler_config = vllm_config.scheduler_config
    model_config = vllm_config.model_config

    # A separate draft model shares the target model's CacheConfig and must use
    # its resolved cache layout. Model-free proposers may alias the target as
    # draft_model_config, so exclude that case.
    spec_cfg = vllm_config.speculative_config
    if (
        spec_cfg is not None
        and model_config is spec_cfg.draft_model_config
        and model_config is not spec_cfg.target_model_config
    ):
        return

    if not cache_config:
        return

    if cache_config.block_size is None:
        cache_config.block_size = 128

    if is_c8_mxfp_kv_quant(vllm_config):
        # Preserve explicit sizes across the generic 128-token override below.
        # The loaded backends resolve the page size before cache planning.
        return

    if not scheduler_config or not model_config:
        return

    if model_config.hf_config.model_type == "deepseek_v4":
        # CacheConfig resolves an omitted --block-size on its own default above, so
        # block_size cannot be None here.
        if cache_config.block_size not in [32, 64, 128]:
            logger.warning(
                "For deepseek_v4 model, block size should be 32, 64 or 128. "
                "Setting block size to 32 for better performance."
            )
            cache_config.block_size = 32
        return

    if model_config.is_hybrid:
        # Hybrid attention+mamba models rely on the model-specific sizing
        # logic rather than the generic platform default.
        return

    if cache_config.block_size != 128:
        if cache_config.enable_prefix_caching or scheduler_config.enable_chunked_prefill:
            logger.info("Block size is set to 128 if prefix cache or chunked prefill is enabled.")
            cache_config.block_size = 128
            return

    try:
        ascend_config = get_ascend_config()
    except RuntimeError:
        ascend_config = None
    if ascend_config is not None and ascend_config.xlite_graph_config.enabled and cache_config.block_size > 128:
        logger.warning(
            "Setting block size for xlite compatibility. "
            "original_block_size=%d, new_block_size=128. "
            "xlite_graph_config requires block_size <= 128.",
            cache_config.block_size,
        )
        cache_config.block_size = 128


def dispose_layer(layer: Any):
    for attr_name in dir(layer):
        attr_value = getattr(layer, attr_name)
        if isinstance(attr_value, torch.Tensor):
            dispose_tensor(attr_value)


def is_rl_weight_update_enabled(vllm_config: VllmConfig) -> bool:
    """Whether this deployment takes part in an RL weight update loop.

    RL rollout workers receive weights through vLLM's layerwise reload, which
    writes every checkpoint parameter back into the storage that exists when
    the transaction starts. A parameter whose storage was released therefore
    has no valid reload destination, so whoever would release it must keep it
    while this returns ``True``.

    Two switches mark such a deployment: the Ascend RL defaults
    (``additional_config.rl_config.enabled``) and the upstream weight transfer
    service (``--weight-transfer-config``), which is how a rollout worker
    declares that a trainer may update its weights in place.
    """
    return get_ascend_config().rl_config.enabled or vllm_config.weight_transfer_config is not None


def check_kv_extra_config(vllm_config):
    def _check(name: str, config: dict):
        tp_key = "tp_size"
        dp_key = "dp_size"
        if tp_key in config:
            config_tp = config[tp_key]
            vllm_tp = vllm_config.parallel_config.tensor_parallel_size
            if config_tp != vllm_tp:
                raise ValueError(
                    f"KV transfer '{name}' config has a conflicting tensor parallel size. "
                    f"Expected {vllm_tp}, but got {config_tp}."
                )
        if dp_key in config:
            config_dp = config[dp_key]
            vllm_dp = vllm_config.parallel_config.data_parallel_size
            if config_dp != vllm_dp:
                raise ValueError(
                    f"KV transfer '{name}' config has a conflicting data parallel size. "
                    f"Expected {vllm_dp}, but got {config_dp}."
                )

    if vllm_config.kv_transfer_config.is_kv_producer:
        _check("prefill", vllm_config.kv_transfer_config.get_from_extra_config("prefill", {}))
    if vllm_config.kv_transfer_config.is_kv_consumer:
        _check("decode", vllm_config.kv_transfer_config.get_from_extra_config("decode", {}))


def is_gqa_backend(vllm_config: VllmConfig) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False

    if getattr(model_config, "is_deepseek_mla", False) or getattr(model_config, "use_mla", False):
        return False

    model_arch_config = getattr(model_config, "model_arch_config", None)
    total_num_attention_heads = getattr(model_arch_config, "total_num_attention_heads", None)
    get_total_num_kv_heads = getattr(model_config, "get_total_num_kv_heads", None)
    if total_num_attention_heads is None or not callable(get_total_num_kv_heads):
        return False

    total_num_kv_heads = get_total_num_kv_heads()
    if total_num_kv_heads is None:
        return False

    return total_num_attention_heads != total_num_kv_heads


def uses_mooncake_connector(kv_transfer_config: Any) -> bool:
    mooncake_connector_names = {"MooncakeConnector", "MooncakeConnectorV1", "MooncakeConnectorV2"}
    return bool(_collect_kv_connector_names(kv_transfer_config) & mooncake_connector_names)


def uses_ascend_store_memcache(kv_transfer_config: Any) -> bool:
    """Find an AscendStoreConnector using the Memcache backend, including in MultiConnector."""
    if isinstance(kv_transfer_config, (list, tuple)):
        return any(uses_ascend_store_memcache(item) for item in kv_transfer_config)

    if isinstance(kv_transfer_config, dict):
        connector = kv_transfer_config.get("kv_connector")
        extra_config = kv_transfer_config.get("kv_connector_extra_config")
    else:
        connector = getattr(kv_transfer_config, "kv_connector", None)
        extra_config = getattr(kv_transfer_config, "kv_connector_extra_config", None)

    if isinstance(extra_config, dict):
        backend = extra_config.get("backend", "mooncake")
        connectors = extra_config.get("connectors", [])
    else:
        backend = getattr(extra_config, "backend", "mooncake")
        connectors = getattr(extra_config, "connectors", [])

    if connector == "AscendStoreConnector":
        if isinstance(backend, str) and backend.lower() == "memcache":
            return True

    return uses_ascend_store_memcache(connectors)


def _collect_kv_connector_names(value: Any) -> set[str]:
    connector_names: set[str] = set()
    if isinstance(value, dict):
        connector = value.get("kv_connector")
        if isinstance(connector, str):
            connector_names.add(connector)
        for nested_value in value.values():
            connector_names.update(_collect_kv_connector_names(nested_value))
    elif isinstance(value, (list, tuple)):
        for nested_value in value:
            connector_names.update(_collect_kv_connector_names(nested_value))
    else:
        connector = getattr(value, "kv_connector", None)
        if isinstance(connector, str):
            connector_names.add(connector)
        extra_config = getattr(value, "kv_connector_extra_config", None)
        if isinstance(extra_config, (dict, list, tuple)):
            connector_names.update(_collect_kv_connector_names(extra_config))
    return connector_names


def singleton(cls):
    instances = {}

    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]

    return get_instance


def enable_sfa_dcp_force_tmajor_restore() -> bool:
    # Read from the validated AscendConfig singleton (additional-config key
    # sfa_dcp_force_tmajor_restore), so the value
    # benefits from @config type validation (bool lax coercion).
    from vllm_ascend.ascend_config import get_ascend_config

    return get_ascend_config().sfa_dcp_force_tmajor_restore


@lru_cache(maxsize=1)
def enable_pcp_o_proj_weight_sharding() -> bool:
    """Whether PCP shards O-proj weights across its communication group."""
    from vllm_ascend.ascend_config import get_ascend_config

    return get_ascend_config().enable_pcp_o_proj_weight_sharding


@lru_cache(maxsize=1)
def enable_pcp_embedding_lmhead_weight_sharding() -> bool:
    """Whether PCP shards embedding and LM Head weights."""
    from vllm_ascend.ascend_config import get_ascend_config

    return get_ascend_config().enable_pcp_embedding_lmhead_weight_sharding


def check_gdn_layer(vllm_config) -> bool:
    """
    Detect a model with GDN attention from either supported HF config shape.
    """
    if not hasattr(vllm_config, "model_config"):
        return False

    model_config = vllm_config.model_config
    if not hasattr(model_config, "hf_config"):
        return False

    hf_config = model_config.hf_config
    for config in (hf_config, getattr(hf_config, "text_config", None)):
        if config is None:
            continue
        # Most hybrid models expose layer_types. Kimi Linear/K3 instead
        # exposes the equivalent is_linear_attn property.
        layer_types = getattr(config, "layer_types", None) or []
        if "linear_attention" in layer_types or bool(getattr(config, "is_linear_attn", False)):
            return True

    return False


def get_rope_dim(vllm_config):
    model_config = vllm_config.model_config

    if model_config.use_mla:
        rope_dim = model_config.hf_text_config.qk_rope_head_dim
    else:
        rope_dim = model_config.get_head_size()
        # For models using partial rope like Qwen3-Next.
        if hasattr(model_config.hf_text_config, "partial_rotary_factor"):
            rope_dim = int(rope_dim * model_config.hf_text_config.partial_rotary_factor)
        elif hasattr(model_config.hf_text_config, "rotary_dim"):
            rope_dim = int(model_config.hf_text_config.rotary_dim)

    return rope_dim


def calc_split_factor(num_list: list[int]):
    total = sum(num_list)
    return [total / num for num in num_list]


# NOTE: The last two dimensions of ND are transferred to NZ
def trans_nd_to_nz(cache_tensor: torch.Tensor):
    assert len(cache_tensor.shape) >= 2
    batch = cache_tensor.shape[:-2]
    a, b = cache_tensor.shape[-2], cache_tensor.shape[-1]

    dtype = cache_tensor.dtype
    if dtype == torch.int8:
        a0, b0 = 16, 32
    else:
        a0, b0 = 16, 16

    nz_shape = list(batch) + [math.ceil(b / b0), math.ceil(a / a0), a0, b0]

    # Generate the axis order for the transpose operation.
    offset = len(cache_tensor.shape) - 2
    base = [2, 0, 1, 3]
    array_trans = [i for i in range(offset)] + [i + offset for i in base]
    # Perform shape transformation and transpose operation.
    *_, n1, m1, m0, n0 = nz_shape
    cache_tensor = cache_tensor.reshape(nz_shape[:-4] + [m1, m0, n1, n0])
    cache_tensor = cache_tensor.permute(*array_trans)
    return cache_tensor


def parse_layer_idx(prefix: str) -> int | None:
    """Extract the layer index from a module prefix string like 'model.layers.0.self_attn'."""
    match = re.search(r"layers\.(\d+)", prefix)
    return int(match.group(1)) if match else None


def is_mtp_layer(hf_config: Any, layer_name: str | None) -> bool:
    """Whether ``layer_name`` belongs to an MTP/nextn layer rather than the backbone.

    MTP layers live past the backbone in two naming styles: an explicit
    ``mtp`` segment, or a layer index at or beyond ``num_hidden_layers``.
    Callers that need a bounded range can also consult
    ``num_nextn_predict_layers``; this helper answers the coarser
    "is this layer part of the model's speculative head" question.
    """
    layer_name = layer_name or ""
    num_hidden_layers = getattr(hf_config, "num_hidden_layers", None)
    if not isinstance(num_hidden_layers, int):
        return False
    if ".mtp." in f".{layer_name}.":
        return True
    layer_id = parse_layer_idx(layer_name)
    if layer_id is None:
        return False
    return layer_id >= num_hidden_layers


def kv_cache_spec_uses_sparse_sfa_c8(kv_cache_spec) -> bool:
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

    return isinstance(kv_cache_spec, AscendMLAAttentionSpec) and bool(kv_cache_spec.cache_sparse_sfa_c8)


def kv_cache_spec_uses_packed_sfa_main_cache(kv_cache_spec) -> bool:
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec

    return isinstance(kv_cache_spec, AscendMLAAttentionSpec) and bool(kv_cache_spec.uses_packed_sfa_main_cache)


def is_hidden_state_cache_spec(spec) -> bool:
    """Whether ``spec`` marks an ``extract_hidden_states`` cache-only layer."""
    from vllm.v1.kv_cache_interface import HiddenStateCacheSpec

    return isinstance(spec, HiddenStateCacheSpec)


@lru_cache(maxsize=1)
def _libc_getenv():
    import ctypes

    libc = ctypes.CDLL(None)
    libc.getenv.argtypes = [ctypes.c_char_p]
    libc.getenv.restype = ctypes.c_char_p
    return libc.getenv


def get_c_env(name: str, encoding: str = "utf-8") -> str | None:
    """Read env via C getenv; returns None if unset."""
    raw = _libc_getenv()(name.encode(encoding))
    if raw is None:
        return None
    return raw.decode(encoding)


def is_rot_weight_used(vllm_config: VllmConfig = None):
    global _IS_ROT_WEIGHT_USED
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    if _IS_ROT_WEIGHT_USED is None and vllm_config is not None:
        quant_description = getattr(vllm_config.quant_config, "quant_description", None)
        _IS_ROT_WEIGHT_USED = quant_description.get("is_rot_used", False) if quant_description is not None else False
    return _IS_ROT_WEIGHT_USED


def enable_sfa(vllm_config) -> bool:
    """Whether the model uses SFA for its main attention cache."""
    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if hf_text_config is None:
        return False
    return hasattr(hf_text_config, "index_topk") and not hasattr(hf_text_config, "compress_ratios")


def get_optional_path(model_path: str) -> Path:
    return Path(model_path) / "optional"


def _has_global_rotation_tensor(optional_path: Path) -> bool:
    for weights_path in optional_path.rglob("*.safetensors"):
        if weights_path.is_file():
            with safe_open(weights_path, framework="pt") as weights:
                tensor_keys = weights.keys()
            if "global_rotation" in tensor_keys:
                return True
    return False


def get_rotation_path(vllm_config: VllmConfig) -> Path | None:
    quant_config = vllm_config.quant_config
    if quant_config is None:
        return None
    target_model_path = vllm_config.model_config.model
    quant_description = getattr(quant_config, "quant_description", None) or {}
    try:
        rotation_relative_path = quant_description["optional"]["quarot"]["rotation_map"]["global_rotation"]
    except (KeyError, TypeError):
        if _has_global_rotation_tensor(get_optional_path(target_model_path)):
            raise ValueError(
                f"Invalid model weights for {target_model_path}. "
                "quant_model_description.json is missing optional.quarot.rotation_map.global_rotation."
            ) from None
        return None
    return Path(target_model_path) / rotation_relative_path


def get_rotation_matrix(rotation_path: Path | None) -> torch.Tensor:
    """Load the global rotation matrix."""
    try:
        safetensor_data = load_file(rotation_path)
        Q = safetensor_data["global_rotation"]
        return Q
    except Exception as e:
        logger.error(
            "Failed to load rotation weight from '%s'. If you want to use quarot model with eagle3, take a check.",
            rotation_path,
        )
        raise e


def _is_glm_model(model_config) -> bool:
    """Return True if the target model belongs to the GLM series.

    Detection is based on the model_type string (covers glm, chatglm, glm4,
    glm4_moe, glm4_moe_lite, glm4_1v, glm_ocr, glm_moe_dsa, etc).
    """
    hf_text_config = getattr(model_config, "hf_text_config", None)
    model_type = getattr(hf_text_config, "model_type", "") or ""
    return "glm" in str(model_type).lower()
