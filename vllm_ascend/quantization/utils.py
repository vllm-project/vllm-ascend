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

from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch_npu  # noqa: F401
from vllm import envs
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.quantization.mx_scale_policy import (
    DEFAULT_MX_QUANT_SCALE_POLICY,
    DynamicMXQuantScaleAlg,
    MXQuantScalePolicy,
    extract_mx_quant_scale_policy,
    get_active_init_mx_quant_scale_policy,
    resolve_model_mx_quant_scale_policy,
)
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    enable_custom_op,
    enable_sfa,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization import QuantizationConfig


# HiFloat4 dtypes are provided by the CANN 9.3.0 torch_npu stack. The scale is
# a plain float32 tagged `hifloat4_scale` (vs MXFP4's uint8 e8m0). Resolve them
# on use: A5 builds do not expose these attributes, and importing this module
# must not fail there.
# TODO: Remove these lazy accessors and the lazy HiF4 parser mapping once the
# torch_npu versions are unified and A5 builds also expose these dtypes.
def get_hif4_x2_dtype() -> torch.dtype:
    """Return the packed HiFloat4 dtype; resolved only on a HiF4 path."""
    return torch_npu.hifloat4_x2


def get_hif4_scale_dtype() -> torch.dtype:
    """Return the HiFloat4 scale dtype; resolved only on a HiF4 path."""
    return torch_npu.hifloat4_scale


# TODO(zzzzzz198): Currently three formats(float8_e8m0fnu, float4_e2m1fn_x2, hifloat8) have to be
# specified for some operators like GMM in Ascend950, while float8_e4m3fn does not. Remove these
# filterations when operators allow to pass data with these three dtypes directly.
QUANT_DTYPES = (torch_npu.float4_e2m1fn_x2, torch_npu.hifloat8)
SCALE_DTYPES = (torch_npu.float8_e8m0fnu,)

# HiFloat4 activation quantization uses the delivered ``cann_ops_nn`` ops instead
# of the ``torch_npu`` wrappers, whose prototypes do not match the CANN 9.3.0
# aclnn interface. The package is imported on use so that a tree without it can
# still import this module.


def hif4_dynamic_quant(hidden_states: torch.Tensor, axis: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize activations to HiFloat4.

    Returns the packed activation (``uint8``, two HiFloat4 codes per byte) and the
    per-token ``float32`` scale carrying the trailing block dim, ready for the
    matmul calls that label them ``hifloat4_x2`` / ``hifloat4_scale``.
    """
    import cann_ops_nn  # noqa: F401

    return torch.ops.cann_ops_nn.dynamic_hi_f4_quant(hidden_states, axis=axis)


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
    """SwiGLU fused with the HiFloat4 requant, returning (packed activation, scale)."""
    import cann_ops_nn  # noqa: F401

    return torch.ops.cann_ops_nn.swiglu_hi_f4_quant(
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


# CANN DynamicMxQuantV3 MXFP8 supports only OCP FP8 formats (not Ascend HiFloat8).
_FP8_DYNAMIC_MX_QUANT_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)
MXFP4_DYNAMIC_MX_QUANT_DTYPE = torch_npu.float4_e2m1fn_x2


def _is_fp4_dynamic_mx_quant_dtype(dst_type: torch.dtype | int | None) -> bool:
    if dst_type is None:
        return False
    torch_fp4 = getattr(torch, "float4_e2m1fn_x2", None)
    return dst_type == torch_npu.float4_e2m1fn_x2 or (torch_fp4 is not None and dst_type == torch_fp4)


def _find_mx_quant_scale_policy(vllm_config) -> MXQuantScalePolicy | None:
    quant_config = getattr(vllm_config, "quant_config", None)
    if quant_config is None:
        return None

    quant_policy = extract_mx_quant_scale_policy(quant_config)
    if quant_policy is not None:
        return quant_policy

    active_policy = get_active_init_mx_quant_scale_policy()
    if active_policy is not None:
        return active_policy

    return resolve_model_mx_quant_scale_policy(getattr(vllm_config, "model_config", None))


def get_mx_quant_scale_policy(vllm_config=None) -> MXQuantScalePolicy:
    """Return the active MX quantization scale policy for ``vllm_config``.

    Resolution order (returns ``DEFAULT_MX_QUANT_SCALE_POLICY`` immediately
    when ``vllm_config.quant_config`` is ``None``):
    1. Explicit ``quant_config.mx_quant_scale_policy`` override.
    2. Model-owned policy scoped to the active ``initialize_model`` call
       (isolating target and draft models that share a ``quant_config``).
    3. Model-owned policy resolved from ``vllm_config.model_config``'s model
       class.
    4. ``DEFAULT_MX_QUANT_SCALE_POLICY``.
    """
    if vllm_config is None:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()

    policy = _find_mx_quant_scale_policy(vllm_config)
    return policy if policy is not None else DEFAULT_MX_QUANT_SCALE_POLICY


def _resolve_supported_mx_quant_scale_policy(vllm_config=None, profile=None) -> MXQuantScalePolicy:
    if profile is None:
        profile = get_current_hardware_profile()
    if not profile.supports(HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE):
        return DEFAULT_MX_QUANT_SCALE_POLICY
    policy = get_mx_quant_scale_policy(vllm_config)
    if policy.required_capability is not None and not profile.supports(policy.required_capability):
        return DEFAULT_MX_QUANT_SCALE_POLICY
    return policy


def get_dynamic_mx_quant_scale_alg(
    vllm_config=None,
    dst_type: torch.dtype | int | None = None,
) -> int:
    """Select the MX scale algorithm used by DynamicMxQuantV3.

    ``scale_alg=0`` derives a shared exponent directly from the block's
    maximum absolute value, which clamps values in ``[448 * 2^k, 512 * 2^k)``
    to the FP8 E4M3 finite ceiling. ``scale_alg=1`` (``CEIL``) rounds the
    E8M0 scale exponent up to keep activations in FP8 range. Models can
    declare their preferred ``MXQuantScalePolicy`` (or
    ``model_config.dynamic_mx_quant_scale_alg``); when ``dst_type`` is packed
    MXFP4, the policy's ``fp4_scale_alg`` is used (defaulting ``CEIL`` to
    ``FP4_CEIL=2`` unless explicitly separated, as in Qwen3.5 where MXFP8 uses
    ``CEIL`` while MXFP4 keeps ``MAX_EXPONENT``). Other unsupported
    destination dtypes keep ``0``.
    """
    profile = get_current_hardware_profile()
    if not profile.supports(HardwareCapability.DYNAMIC_MX_QUANT_SCALE_ALG_ONE):
        return int(DynamicMXQuantScaleAlg.MAX_EXPONENT)

    is_fp4 = _is_fp4_dynamic_mx_quant_dtype(dst_type)
    if dst_type is not None and dst_type not in _FP8_DYNAMIC_MX_QUANT_DTYPES and not is_fp4:
        return int(DynamicMXQuantScaleAlg.MAX_EXPONENT)

    if is_fp4:
        if vllm_config is not None:
            return int(_resolve_supported_mx_quant_scale_policy(vllm_config, profile).fp4_scale_alg)

        from vllm.forward_context import get_forward_context, is_forward_context_available

        fc_kwargs = get_forward_context().additional_kwargs if is_forward_context_available() else None
        if fc_kwargs is not None and fc_kwargs.get("dynamic_mx_quant_fp4_scale_alg") is not None:
            fp4_alg = DynamicMXQuantScaleAlg(fc_kwargs["dynamic_mx_quant_fp4_scale_alg"])
            if fp4_alg == DynamicMXQuantScaleAlg.CEIL:
                return int(DynamicMXQuantScaleAlg.FP4_CEIL)
            return int(fp4_alg)

        from vllm.config import get_current_vllm_config

        try:
            current_config = get_current_vllm_config()
        except AssertionError:
            current_config = None
        declared_policy = _find_mx_quant_scale_policy(current_config) if current_config is not None else None
        if declared_policy is not None:
            if declared_policy.required_capability is not None and not profile.supports(
                declared_policy.required_capability
            ):
                return int(DynamicMXQuantScaleAlg.MAX_EXPONENT)
            return int(declared_policy.fp4_scale_alg)

        if fc_kwargs is not None:
            legacy_alg = fc_kwargs.get("dynamic_mx_quant_scale_alg")
            if legacy_alg is not None:
                scale_alg = DynamicMXQuantScaleAlg(legacy_alg)
                if scale_alg == DynamicMXQuantScaleAlg.CEIL:
                    return int(DynamicMXQuantScaleAlg.FP4_CEIL)
                return int(scale_alg)

        if current_config is None:
            return int(DynamicMXQuantScaleAlg.MAX_EXPONENT)
        return int(_resolve_supported_mx_quant_scale_policy(current_config, profile).fp4_scale_alg)

    scale_alg: int | None = None
    if vllm_config is None:
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if is_forward_context_available():
            scale_alg = get_forward_context().additional_kwargs.get("dynamic_mx_quant_scale_alg")

    if scale_alg is None:
        scale_alg = _resolve_supported_mx_quant_scale_policy(vllm_config, profile).fp8_scale_alg
    else:
        scale_alg = DynamicMXQuantScaleAlg(scale_alg)

    return int(scale_alg)


def get_mc2_dynamic_mx_quant_scale_alg(vllm_config=None) -> int:
    """Select the MX scale policy for MC2 expert-parallel dispatch/combine."""
    return int(DynamicMXQuantScaleAlg(_resolve_supported_mx_quant_scale_policy(vllm_config).mc2_scale_alg))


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
        "The current MLA-related models adopt static quantization. "
        "KV quantization is configured via `--kv-cache-dtype` upon service startup, "
        "and the corresponding quantized weights are required."
    )


# SwiGLU halves the combined gate+up width N, and MX scales are stored in pairs of 32-element groups.
# Align N and logical K (2 * packed_k for FP4) to 128.
_GMM_SWIGLU_OAI_NK_ALIGNMENT = 128


def can_use_gmm_swiglu_oai_mx_quant(vllm_config, *, n: int, k: int) -> bool:
    return (
        vllm_config.lora_config is None
        and get_dynamic_mx_quant_scale_alg(vllm_config) == DynamicMXQuantScaleAlg.CEIL
        and enable_custom_op()
        and n % _GMM_SWIGLU_OAI_NK_ALIGNMENT == 0
        and k % _GMM_SWIGLU_OAI_NK_ALIGNMENT == 0
    )
