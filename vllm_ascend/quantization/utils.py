#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

from enum import IntEnum
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch_npu  # noqa: F401
from vllm import envs
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    enable_custom_op,
    enable_sfa,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationConfig

# HiFloat4 dtypes are newer torch_npu symbols than the MXFP ones above: guard
# with getattr so older torch_npu builds without hifloat4 support still import
# this module (they simply cannot run W4A4_HIF4 workloads). The scale is a
# plain float32 tagged `hifloat4_scale` (vs MXFP4's uint8 e8m0).
# TODO(hif4): drop the guards (and the None filtering below) once torch_npu
# with hifloat4 dtypes is the minimum supported version.
HIFLOAT4_X2_DTYPE = getattr(torch_npu, "hifloat4_x2", getattr(torch, "hifloat4_x2", None))
HIFLOAT4_SCALE_DTYPE = getattr(torch_npu, "hifloat4_scale", getattr(torch, "hifloat4_scale", None))

# TODO(zzzzzz198): Currently three formats(float8_e8m0fnu, float4_e2m1fn_x2, hifloat8) have to be
# specified for some operators like GMM in Ascend950, while float8_e4m3fn does not. Remove these
# filterations when operators allow to pass data with these three dtypes directly.
QUANT_DTYPES = tuple(d for d in (torch_npu.float4_e2m1fn_x2, torch_npu.hifloat8, HIFLOAT4_X2_DTYPE) if d is not None)
SCALE_DTYPES = tuple(d for d in (torch_npu.float8_e8m0fnu, HIFLOAT4_SCALE_DTYPE) if d is not None)

# HiFloat4 activation quantization is served by the delivered ``cann_ops_nn``
# package: ``torch.ops.cann_ops_nn.dynamic_hi_f4_quant``. Its generated C++
# wrapper allocates the hifloat4 / hifloat4_scale outputs internally and hands
# back the packed bytes as ``uint8`` plus a ``float32`` per-token scale -- the
# contract every consumer in this tree already expects, and the same one the
# unit tests mock. It must be used instead of ``torch_npu.npu_dynamic_hi_f4_quant``:
# the torch_npu wrapper forwards straight to ``aclnnDynamicHiF4Quant``, whose
# OpDef declares ``hifloat4`` / ``hifloat4_scale`` outputs. This torch build
# registers neither as an allocatable dtype, so the output aclTensor is built
# with nil storage and the call segfaults inside ``NnopbaseAddOutput``.
_CANN_OPS_NN_PACKAGE = "cann_ops_nn"
_HIF4_QUANT_OP_NAME = "dynamic_hi_f4_quant"

# The fused SwiGLU + HiFloat4 requant carries the same hazard, and CANN 9.3.0
# turned it into a hard failure: ``aclnnSwigluHiF4QuantGetWorkspaceSize`` grew
# an ``int64_t scaleAlg`` argument, while ``torch_npu`` still ships the wrapper
# compiled against the pre-9.3.0 prototype (nine arguments, no ``scaleAlg``).
# The call then misaligns everything after ``axis`` and the kernel reads an
# ``int64_t`` where it expects the output aclTensor, segfaulting inside
# ``NnopbaseAddOutput`` -> ``aclTensor::GetStorageFormat``. The delivered
# package tracks the CANN header (9.3.0 exposes
# ``cann_ops_nn::swiglu_hi_f4_quant(..., int scale_alg=0)``), so prefer it and
# fall back to torch_npu for older packages that do not ship the op yet.
_HIF4_SWIGLU_OP_NAME = "swiglu_hi_f4_quant"


# The package is resolved on first use through ``import_module``: a tree without
# it must still import this module, and a dynamic import keeps the type checker
# from requiring stubs for a delivered package.
@lru_cache
def _load_hif4_dynamic_quant_op():
    """Return the delivered HiFloat4 dynamic-quant op, importing its package once."""
    try:
        import_module(_CANN_OPS_NN_PACKAGE)
        return getattr(getattr(torch.ops, _CANN_OPS_NN_PACKAGE), _HIF4_QUANT_OP_NAME)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"W4A4_HIF4 requires {_CANN_OPS_NN_PACKAGE}.{_HIF4_QUANT_OP_NAME} from a matching ops-nn package."
        ) from exc


def hif4_dynamic_quant(hidden_states: torch.Tensor, axis: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize activations to HiFloat4.

    Returns the packed activation (``uint8``, two HiFloat4 codes per byte) and the
    per-token ``float32`` scale carrying the trailing block dim, ready for the
    matmul calls that label them ``hifloat4_x2`` / ``hifloat4_scale``.
    """
    return _load_hif4_dynamic_quant_op()(hidden_states, axis=axis)


@lru_cache
def _load_hif4_swiglu_op():
    """Return the delivered SwiGLU+HiFloat4 op, or ``None`` when the package lacks it.

    Unlike the dynamic-quant op, this one is optional: CANN 9.2.0's package does
    not ship it and the torch_npu wrapper is unambiguous there, so the caller
    falls back instead of failing. A package that imports but registers no
    ``torch.ops`` namespace lands in the same branch as a missing package: the
    namespace lookup raises ``AttributeError``, which the dynamic-quant loader
    already treats as part of this load path.
    """
    try:
        import_module(_CANN_OPS_NN_PACKAGE)
        return getattr(getattr(torch.ops, _CANN_OPS_NN_PACKAGE), _HIF4_SWIGLU_OP_NAME, None)
    except (ImportError, AttributeError):
        return None


def hif4_swiglu_quant(
    hidden_states: torch.Tensor,
    *,
    activate_dim: int = -1,
    activate_left: bool = True,
    swiglu_mode: int = 0,
    clamp_limit: float,
    glu_alpha: float = 1.702,
    glu_bias: float = 1.0,
    axis: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SwiGLU fused with the HiFloat4 requant, returning (packed activation, scale).

    The delivered op is preferred because it is built against the installed CANN
    header; ``torch_npu``'s wrapper is kept as the fallback for CANN 9.2.0.
    """
    op = _load_hif4_swiglu_op()
    if op is not None:
        return op(
            hidden_states,
            activate_dim=activate_dim,
            activate_left=activate_left,
            swiglu_mode=swiglu_mode,
            clamp_limit=clamp_limit,
            glu_alpha=glu_alpha,
            glu_bias=glu_bias,
            axis=axis,
        )

    return torch_npu.npu_swiglu_hi_f4_quant(
        hidden_states,
        activate_dim=activate_dim,
        activate_left=activate_left,
        swiglu_mode=swiglu_mode,
        clamp_limit=clamp_limit,
        glu_alpha=glu_alpha,
        glu_bias=glu_bias,
        axis=axis,
    )


def is_fused_moe_layer(layer: torch.nn.Module) -> bool:
    from vllm.model_executor.layers.fused_moe import MoERunner, RoutedExperts

    return isinstance(layer, (MoERunner, RoutedExperts))


class DynamicMXQuantScaleAlg(IntEnum):
    MAX_EXPONENT = 0
    CEIL = 1
    FP4_CEIL = 2


def get_dynamic_mx_quant_scale_alg(vllm_config=None, dst_type=None) -> int:
    """Select the MX scale algorithm used by DynamicMxQuantV3.

    ``scale_alg=0`` derives a shared exponent directly from the block's
    maximum absolute value. ``scale_alg=1`` (``CEIL``) rounds the E8M0 scale
    exponent up to avoid quantization overflow for FP8 (required by MiniMax M3
    checkpoints); when ``dst_type`` is packed MXFP4, ``CEIL`` maps to
    ``FP4_CEIL=2``.
    """
    if not get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE):
        return DynamicMXQuantScaleAlg.MAX_EXPONENT

    scale_alg = None
    if vllm_config is None:
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if is_forward_context_available():
            scale_alg = get_forward_context().additional_kwargs.get("dynamic_mx_quant_scale_alg")

    if scale_alg is None:
        if vllm_config is None:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()

        model_config = vllm_config.model_config
        architectures = getattr(model_config, "architectures", None) or ()
        if isinstance(architectures, str):
            architectures = (architectures,)
        hf_text_config = getattr(model_config, "hf_text_config", None)
        model_type = getattr(hf_text_config, "model_type", None)
        if (
            any(isinstance(arch, str) and arch.startswith("MiniMaxM3") for arch in architectures)
            or model_type == "minimax_m3"
        ):
            scale_alg = DynamicMXQuantScaleAlg.CEIL
        else:
            scale_alg = DynamicMXQuantScaleAlg.MAX_EXPONENT

    if (
        dst_type is not None
        and scale_alg == DynamicMXQuantScaleAlg.CEIL
        and dst_type in (torch_npu.float4_e2m1fn_x2, torch.float4_e2m1fn_x2)
    ):
        return DynamicMXQuantScaleAlg.FP4_CEIL
    return int(scale_alg)


def get_model_file(
    model: str | Path,
    filename: str,
    revision: str | None = None,
) -> Path | None:
    """Get a file from local model directory or download from remote repo.

    This function handles both local paths and remote repository IDs,
    automatically downloading files from HuggingFace Hub or ModelScope
    if they are not already cached.

    Args:
        model: Local directory path or HuggingFace/ModelScope repo id.
        filename: Name of the file to retrieve (e.g., "config.json").
        revision: Optional revision (branch, tag, or commit hash) for remote repos.

    Returns:
        Path to the file if found, None otherwise.
    """
    # Check if it's a local path
    model_path = Path(model) if isinstance(model, str) else model
    if model_path.exists():
        file_path = model_path / filename
        return file_path if file_path.exists() else None

    # Remote repo: try to download from HF Hub or ModelScope
    try:
        if envs.VLLM_USE_MODELSCOPE:
            from modelscope.hub.file_download import model_file_download  # type: ignore[import-untyped]

            downloaded_path = model_file_download(
                model_id=str(model),
                file_path=filename,
                revision=revision,
            )
            return Path(downloaded_path)
        else:
            from huggingface_hub import hf_hub_download

            downloaded_path = hf_hub_download(
                repo_id=str(model),
                filename=filename,
                revision=revision,
            )
            return Path(downloaded_path)
    except Exception as e:
        logger.warning("Could not download %s from %s: %s", filename, model, e)
        return None


def detect_quantization_method(model: str, revision: str | None = None) -> str | None:
    """Auto-detect the ModelSlim (Ascend) quantization method from model files.

    Only ModelSlim needs file-based auto-detection here: ModelSlim-quantized
    checkpoints carry their quantization description in a dedicated
    ``quant_model_description.json`` file which upstream vLLM does not know
    about.  All other quantization formats (compressed-tensors, fp8, gptq, ...)
    declare ``quantization_config.quant_method`` in ``config.json`` and are
    already auto-detected by upstream vLLM's
    ``ModelConfig._verify_quantization``, so re-detecting them here would be
    redundant.

    Works with both local directories (``/path/to/model``) and remote
    repository identifiers (``org/model-name``).  For remote repos the
    lookup goes through the HuggingFace / ModelScope cache, downloading
    config files if not already cached.

    Args:
        model: Local directory path **or** HuggingFace / ModelScope repo id.
        revision: Optional model revision (branch, tag, or commit id).

    Returns:
        ``"ascend"`` for ModelSlim models, or ``None`` if no ModelSlim
        quantization signature is found.
    """
    from vllm_ascend.quantization.configs.modelslim_config import MODELSLIM_CONFIG_FILENAME

    modelslim_path = get_model_file(model, MODELSLIM_CONFIG_FILENAME, revision=revision)
    if modelslim_path is not None:
        return ASCEND_QUANTIZATION_METHOD
    return None


def maybe_auto_detect_quantization(vllm_config) -> None:
    """Auto-detect and apply the ModelSlim quantization on *vllm_config*.

    This should be called during engine initialisation (from
    ``NPUPlatform.check_and_update_config``) **after** ``VllmConfig`` has been
    created but **before** heavy weights are loaded.

    Only ModelSlim detection is performed here (see
    ``detect_quantization_method``).  Quantization formats declared via
    ``quantization_config.quant_method`` in ``config.json`` (compressed-tensors,
    fp8, ...) have already been resolved by upstream vLLM's
    ``ModelConfig._verify_quantization`` before this runs, so
    ``model_config.quantization`` may already be set when we get here.

    Because ``check_and_update_config`` runs *after*
    ``VllmConfig.__post_init__`` has already evaluated
    ``_get_quantization_config`` (which returned ``None`` when
    ``model_config.quantization`` was not set), we must:

    1. Set ``model_config.quantization`` to the detected value.
    2. Recreate ``vllm_config.quant_config`` so that the quantization
        pipeline (``get_quant_config`` → ``QuantizationConfig`` →
        ``get_quant_method`` for every layer) is properly initialised.

    Rules:
        * If the user explicitly set ``--quantization`` (or it was resolved
          from ``config.json``), that value is respected.  A warning is
          emitted when the detected method differs.
        * If no quantization method is set and none is detected, the model
          is loaded as float.

    Args:
        vllm_config: A ``vllm.config.VllmConfig`` instance (mutable).
    """
    model_config = vllm_config.model_config
    model = model_config.model
    revision = model_config.revision
    user_quant = model_config.quantization
    detected = detect_quantization_method(model, revision=revision)

    if detected is None:
        # A non-ModelSlim quantization method may already be set (by the
        # user or resolved from config.json by upstream vLLM); only report
        # the float fallback when nothing is set at all.
        if user_quant is None:
            logger.info_once(
                'No ModelSlim quantization signature detected from model files for "%s". '
                'To force a quantization method, pass "--quantization <method>" explicitly.',
                model,
            )
        return

    if user_quant is not None:
        # User explicitly specified a quantization method (or upstream vLLM
        # resolved one from config.json).
        if user_quant != detected:
            logger.warning_once(
                "Auto-detected quantization method '%s' from model "
                "files for '%s', but quantization is already set to "
                "'%s'. Respecting the existing value. If you encounter "
                "errors during model loading, consider using "
                "'--quantization %s' instead.",
                detected,
                model,
                user_quant,
                detected,
            )
        return

    # No user-specified quantization — apply auto-detected value.
    model_config.quantization = detected
    logger.info_once(
        "Auto-detected quantization method '%s' from model files "
        "for '%s'. To override, pass '--quantization <method>' explicitly.",
        detected,
        model,
    )

    # Recreate quant_config on VllmConfig.  The original __post_init__
    # already ran _get_quantization_config(), but at that point
    # model_config.quantization was None so it returned None.  Now that
    # we've set it, we need to build the actual QuantizationConfig so the
    # downstream model-loading code can use it.
    from vllm.config import VllmConfig as _VllmConfig

    vllm_config.quant_config = _VllmConfig._get_quantization_config(model_config, vllm_config.load_config)


def enable_fa_quant(vllm_config, layer_name=None, *, draft_quant_config: "QuantizationConfig | None" = None) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    quant_config = getattr(vllm_config, "quant_config", None)
    speculative_config = getattr(vllm_config, "speculative_config", None)
    is_dspark_draft = False
    if speculative_config is not None and speculative_config.method == "dspark":
        # V2 keeps the target VllmConfig while constructing a DSpark model.
        # Resolve the live loader tag before applying target-only SFA gates,
        # and use the draft checkpoint's own FA scales/quant recipe.
        from vllm.compilation import backends

        is_dspark_draft = backends.model_tag == "dspark_head"
        if is_dspark_draft:
            from vllm.model_executor.models.utils import get_draft_quant_config

            model_config = speculative_config.draft_model_config
            quant_config = draft_quant_config if draft_quant_config is not None else get_draft_quant_config(vllm_config)
    if model_config is None or not model_config.use_mla:
        return False
    if not is_dspark_draft and enable_sfa(vllm_config):
        return False
    has_fa_recipe = quant_config is not None and getattr(quant_config, "enable_fa_quant", False)
    if is_dspark_draft:
        draft_model_type = getattr(getattr(model_config, "hf_config", None), "model_type", None)
        has_no_weight_quant = quant_config is None and getattr(model_config, "quantization", None) is None
        keep_floating_kv = has_no_weight_quant
        if draft_model_type == "k3_dspark":
            # Kimi DSpark can keep floating KV when it inherits the target cache dtype,
            # including with projection quantization. Explicit FP8 or a missing recipe
            # for declared weight quantization still needs validation.
            keep_floating_kv = (
                getattr(speculative_config, "kv_cache_dtype", None) is None
                and not has_fa_recipe
                and (quant_config is not None or has_no_weight_quant)
            )
        if keep_floating_kv:
            return False
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None or cache_config.cache_dtype not in ["fp8", "int8"]:
        return False
    is_kv_consumer = vllm_config.kv_transfer_config is not None and vllm_config.kv_transfer_config.is_kv_consumer
    if not is_kv_consumer and not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
        return False
    if quant_config is not None and has_fa_recipe:
        if layer_name is not None:
            # Determine whether quantization is enabled at each layer.
            return quant_config.enabling_fa_quant(vllm_config, layer_name)
        else:
            return True
    raise ValueError(
        "The current MLA‑related models adopt static quantization. "
        "KV quantization is configured via `--kv‑cache‑dtype` upon service startup, "
        "and the corresponding quantized weights are required."
    )


# SwiGLU halves the combined gate+up width N, and MX scales are stored in pairs of 32-element groups.
# Align N and logical K (2 * packed_k for FP4) to 128.
_GMM_SWIGLU_OAI_NK_ALIGNMENT = 128


def can_use_gmm_swiglu_oai_mx_quant(vllm_config, *, n: int, k: int) -> bool:
    return (
        not vllm_config.parallel_config.enable_eplb
        and vllm_config.lora_config is None
        and get_dynamic_mx_quant_scale_alg(vllm_config) == DynamicMXQuantScaleAlg.CEIL
        and enable_custom_op()
        and n % _GMM_SWIGLU_OAI_NK_ALIGNMENT == 0
        and k % _GMM_SWIGLU_OAI_NK_ALIGNMENT == 0
    )
