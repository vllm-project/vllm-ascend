from typing import Optional

import torch
from compressed_tensors.quantization import QuantizationArgs
from vllm.config import get_current_vllm_config
from vllm.logger import logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.models.deepseek_v4 import DeepseekV4FP8Config

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, WeightFormat, get_current_hardware_profile
from vllm_ascend.utils import FP8_METHOD, FP8_TO_W8A8_METHOD, NATIVE_FP8_METHOD

from ..methods import get_scheme_class
from ..utils import is_fused_moe_layer

QUANTIZATION_SCHEME_MAP_TYPE = dict[str, dict[str, QuantizationArgs] | None]


def _require_fp8_weight_matmul() -> None:
    """Reject a block-wise FP8 checkpoint on hardware with no FP8 matmul.

    Dequantizing such a checkpoint into the model dtype is not a fallback: the
    result runs an unquantized GEMM from a checkpoint the device can never
    execute as published, at twice the weight footprint. Failing here keeps the
    failure visible instead of serving something else under the FP8 name.
    """
    if get_current_hardware_profile().supports_weight_format(WeightFormat.FP8):
        return
    raise NotImplementedError(
        "Block-wise FP8 checkpoints run on Ascend 950 only, and this device has no FP8 "
        "matmul. Serve the BF16 release of this model instead, or a checkpoint "
        "re-quantized with ModelSlim or LLM-Compressor."
    )


def _use_native_fp8(weight_block_size: tuple[int, int] | None, *, is_moe: bool = False) -> bool:
    """Decide whether this checkpoint runs on the native block-wise FP8 path.

    Native needs ``fp8_mode: "native"``, 128x128 blocks, and no dynamic EPLB
    (whose per-expert weight lists the grouped kernel rejects). Since it is an
    explicit opt-in, an unsupported combination is a hard error rather than a
    silent downgrade to different numbers.
    """
    try:
        ascend_config = get_ascend_config()
    except RuntimeError:
        # Ascend config not initialized yet: keep the historical path.
        return False
    if ascend_config.fp8_mode != "native":
        return False

    # Delayed import: the scheme package reaches back into the quantization
    # package, so importing it at module scope would be circular.
    from vllm_ascend.quantization.methods.w8a8.fp8_block import NATIVE_FP8_BLOCK_SIZE

    if weight_block_size is None or tuple(weight_block_size) != (NATIVE_FP8_BLOCK_SIZE, NATIVE_FP8_BLOCK_SIZE):
        raise ValueError(
            f'fp8_mode is "native" but weight_block_size is {weight_block_size}; the native block-wise FP8 '
            f"path only reads [{NATIVE_FP8_BLOCK_SIZE}, {NATIVE_FP8_BLOCK_SIZE}] tiles. Set "
            'fp8_mode to "mxfp8" to serve this checkpoint through the dequantize-and-requantize path.'
        )
    if get_current_vllm_config().parallel_config.enable_eplb:
        raise ValueError(
            'fp8_mode is "native" but dynamic EPLB keeps per-expert weight lists, which the native block-wise '
            "FP8 grouped matmul does not support. Turn dynamic EPLB off (--enable-eplb), or set fp8_mode to "
            '"mxfp8" to serve dynamic EPLB with this checkpoint.'
        )
    if is_moe and ascend_config.enable_fused_mc2:
        raise ValueError(
            'fp8_mode is "native" but the fused MC2 / MegaMoe path has no block-wise FP8 quant mode, so the '
            "experts cannot run through it. Set additional_config.enable_fused_mc2 to 0, or set fp8_mode to "
            '"mxfp8".'
        )
    return True


def _select_fp8_scheme(weight_block_size: tuple[int, int] | None, *, is_moe: bool) -> str:
    try:
        ascend_config = get_ascend_config()
    except RuntimeError:
        ascend_config = None
    if ascend_config is not None and ascend_config.fp8_mode == "w8a8":
        if not get_current_hardware_profile().supports(HardwareCapability.FP8_TO_W8A8):
            raise ValueError('fp8_mode "w8a8" is supported on Atlas A3.')
        if is_moe and ascend_config.enable_fused_mc2:
            raise ValueError('fp8_mode "w8a8" requires enable_fused_mc2=0 for MoE.')
        return FP8_TO_W8A8_METHOD
    _require_fp8_weight_matmul()
    return NATIVE_FP8_METHOD if _use_native_fp8(weight_block_size, is_moe=is_moe) else FP8_METHOD


@register_quantization_config(FP8_METHOD)
class AscendFp8Config(Fp8Config):
    """Serve checkpoints published under the generic HF ``fp8`` quant method.

    Only the block-wise flavour is supported: weights in ``float8_e4m3fn`` paired
    with a float32 ``weight_scale_inv`` holding one scale per
    ``weight_block_size`` tile. Layers the checkpoint left in bfloat16 are named
    in ``ignored_layers`` / ``modules_to_not_convert`` and fall back to the
    unquantized methods.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.quant_description = {}

    @classmethod
    def get_min_capability(cls) -> int:
        raise NotImplementedError('Ascend hardware dose not support "get_min_capability" feature.')

    def _verify_block_quantization(self) -> None:
        if self.weight_block_size is None:
            raise NotImplementedError(
                "vLLM Ascend serves native FP8 checkpoints only when their scales are stored per "
                "weight block, that is when `quantization_config.weight_block_size` is present in "
                "config.json. This checkpoint uses per-tensor or per-channel FP8 scales, which have "
                "no Ascend execution path yet. Re-quantize it with ModelSlim and serve with "
                "`--quantization ascend`, or use an llm-compressor checkpoint with "
                "`--quantization compressed-tensors`."
            )
        if self.activation_scheme != "dynamic":
            raise NotImplementedError(
                f"vLLM Ascend supports dynamic activation quantization for native FP8 checkpoints, "
                f"but this one declares `activation_scheme: {self.activation_scheme}`."
            )

    def _is_layer_skipped(self, prefix: str) -> bool:
        """Allow flat checkpoint prefixes to match layers under a model wrapper."""
        if not getattr(self, "ignored_layers", None):
            return False

        match_mode = getattr(self, "ignored_layers_match_mode", "exact")
        if is_layer_skipped(prefix, self.ignored_layers, self.packed_modules_mapping, match_mode=match_mode):
            return True

        if match_mode == "suffix":
            return False

        if is_layer_skipped(prefix, self.ignored_layers, self.packed_modules_mapping, match_mode="suffix"):
            logger.warning_once(
                "Layer '%s' was left unquantized because it matched an entry in this "
                "checkpoint's `ignored_layers` / `modules_to_not_convert` only via a "
                "module-prefix suffix, not an exact match. This usually means the "
                "checkpoint's `quantization_config` was written for a different "
                "module-prefix convention than the one vLLM constructed for this model "
                "(for example, a nested conditional-generation wrapper whose language "
                "model lives under a `language_model.` submodule). The layer is being "
                "treated as intentionally unquantized, which is very likely correct, but "
                "you should fix the checkpoint's `ignored_layers` prefixes to match "
                "vLLM's module names directly so this fallback is no longer needed.",
                prefix,
            )
            return True

        return False

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional["QuantizeMethodBase"]:
        # Delayed imports: both modules reach back into the quantization package.
        from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

        from ..method_adapters import (
            AscendFusedMoEMethod,
            AscendLinearMethod,
        )

        is_linear = isinstance(layer, LinearBase)
        is_moe = is_fused_moe_layer(layer)
        if not is_linear and not is_moe:
            return None

        if self._is_layer_skipped(prefix):
            if is_linear:
                return AscendUnquantizedLinearMethod()
            return AscendUnquantizedFusedMoEMethod(layer.moe_config)

        self._verify_block_quantization()
        scheme_method = _select_fp8_scheme(self.weight_block_size, is_moe=is_moe)
        logger.info_once(
            "Using the vLLM Ascend block-wise fp8 Quantization now! fp8_mode=%s",
            {FP8_METHOD: "mxfp8", NATIVE_FP8_METHOD: "native", FP8_TO_W8A8_METHOD: "w8a8"}[scheme_method],
        )
        if is_linear:
            scheme_class = get_scheme_class(scheme_method, "linear")
            assert scheme_class is not None, f"No scheme registered for {scheme_method}/linear"
            return AscendLinearMethod(scheme_class(self.weight_block_size))

        if is_moe:
            scheme_class = get_scheme_class(scheme_method, "moe")
            assert scheme_class is not None, f"No scheme registered for {scheme_method}/moe"
            return AscendFusedMoEMethod(
                scheme_class(self.weight_block_size, layer.moe_config),
                layer.moe_config,
            )

        return None


@register_quantization_config("deepseek_v4_fp8")
class AscendDeepseekV4FP8Config(DeepseekV4FP8Config):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.quant_description = {}

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional["QuantizeMethodBase"]:
        from ..method_adapters import (
            AscendFusedMoEMethod,
            AscendLinearMethod,
        )

        if isinstance(layer, LinearBase):
            scheme_class = get_scheme_class(FP8_METHOD, "ds_linear")
            assert scheme_class is not None, f"No scheme registered for {FP8_METHOD}/ds_linear"
            quant_method = AscendLinearMethod(scheme_class(self.weight_block_size))
            return quant_method
        if is_fused_moe_layer(layer):
            if self.expert_dtype == "fp4":
                scheme_class = get_scheme_class(FP8_METHOD, "ds_w4a8_moe")
                assert scheme_class is not None, f"No scheme registered for {FP8_METHOD}/ds_w4a8_moe"
            else:
                raise NotImplementedError
            quant_method = AscendFusedMoEMethod(scheme_class(), layer.moe_config)
            return quant_method
        return None
