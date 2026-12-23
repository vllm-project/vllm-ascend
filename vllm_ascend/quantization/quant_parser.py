from collections.abc import Iterator, Mapping

import torch
import torch_npu

from vllm_ascend.quantization.utils import get_hif4_scale_dtype, get_hif4_x2_dtype


def _get_hif4_quant_config(quant_type: str) -> dict:
    x2_dtype = get_hif4_x2_dtype()
    scale_dtype = get_hif4_scale_dtype()
    # Modelslim exports the HiFloat4 scheme as "W4A4_HIFP4".
    if quant_type == "W4A4_HIFP4":
        return {
            "act_quant_type": x2_dtype,
            "weight_quant_type": x2_dtype,
            "scale_dtype": scale_dtype,
            "per_token_scale_dtype": scale_dtype,
        }
    if quant_type == "W4A8_HIFP4_MXFP8":
        return {
            "act_quant_type": torch.float8_e4m3fn,
            "weight_quant_type": x2_dtype,
            "scale_dtype": scale_dtype,
            "per_token_scale_dtype": torch_npu.float8_e8m0fnu,
        }
    raise KeyError(quant_type)


class QuantTypeMapping:
    quant_configs = {
        "W8A8_MXFP8": {
            "act_quant_type": torch.float8_e4m3fn,
            "weight_quant_type": None,
            "scale_dtype": torch_npu.float8_e8m0fnu,
            "per_token_scale_dtype": torch_npu.float8_e8m0fnu,
        },
        "W4A4_MXFP4": {
            "act_quant_type": torch_npu.float4_e2m1fn_x2,
            "weight_quant_type": torch_npu.float4_e2m1fn_x2,
            "scale_dtype": torch_npu.float8_e8m0fnu,
            "per_token_scale_dtype": torch_npu.float8_e8m0fnu,
        },
        "W4A8_MXFP": {
            "act_quant_type": torch.float8_e4m3fn,
            "weight_quant_type": torch_npu.float4_e2m1fn_x2,
            "scale_dtype": torch_npu.float8_e8m0fnu,
            "per_token_scale_dtype": torch_npu.float8_e8m0fnu,
        },
        "W4A16_MXFP4": {
            "act_quant_type": None,
            "weight_quant_type": torch_npu.float4_e2m1fn_x2,
            "scale_dtype": torch_npu.float8_e8m0fnu,
            "per_token_scale_dtype": None,
        },
    }

    @staticmethod
    def get_quant_settings():
        # HiF4 dtypes are resolved only when a HiF4 entry is indexed, so
        # importing or using the non-HiF4 mappings does not read them on A5.
        # TODO: Remove the lazy HiF4 mapping once the torch_npu versions are
        # unified and A5 builds also expose the HiF4 dtypes.
        return _LazyQuantTypeMapping()


class _LazyQuantTypeMapping(Mapping[str, dict]):
    _HIF4_QUANT_TYPES = ("W4A4_HIFP4", "W4A8_HIFP4_MXFP8")

    def __getitem__(self, quant_type: str) -> dict:
        if quant_type in self._HIF4_QUANT_TYPES:
            return _get_hif4_quant_config(quant_type)
        return QuantTypeMapping.quant_configs[quant_type]

    def __iter__(self) -> Iterator[str]:
        yield from QuantTypeMapping.quant_configs
        yield from self._HIF4_QUANT_TYPES

    def __len__(self) -> int:
        return len(QuantTypeMapping.quant_configs) + len(self._HIF4_QUANT_TYPES)

    def __contains__(self, quant_type: object) -> bool:
        # Membership checks must not resolve HiF4 dtypes by indexing.
        return quant_type in self._HIF4_QUANT_TYPES or quant_type in QuantTypeMapping.quant_configs


def get_rollback_quant_type(rollback_quant_config):
    rollback_quant_type = "W8A8_MXFP8"
    for k, v in rollback_quant_config.items():
        if "down_proj" in k:
            rollback_quant_type = v
    return rollback_quant_type


def parse_mxfp_quant_params(**kwargs):
    act_quant_type = kwargs.get("act_quant_type", torch.float8_e4m3fn)
    weight_quant_type = kwargs.get("weight_quant_type", torch.float8_e4m3fn)
    scale_type = kwargs.get("scale_type")
    per_token_scale_type = kwargs.get("per_token_scale_type")
    round_mode = kwargs.get("round_mode", "rint")
    return act_quant_type, weight_quant_type, scale_type, per_token_scale_type, round_mode


def parse_quant_moe_down_proj_params(rollback_quant_type, parsed_round_mode):
    # TODO(hif4): modelslim spells the quant type "W4A4_HIFP4"; normalize to
    # the framework-side "W4A4_HIF4" until modelslim aligns.
    if rollback_quant_type == "W4A4_HIFP4":
        rollback_quant_type = "W4A4_HIF4"
    quant_type_mapping = QuantTypeMapping.get_quant_settings()
    cur_rollback_quant_config = quant_type_mapping[rollback_quant_type]
    if rollback_quant_type in ["W4A4_MXFP4", "W4A4_HIF4"]:  # w4a4mxfp4/w4a4hif4 round mode support round、rint
        round_mode = parsed_round_mode
    else:  # mxfp8 only support rint
        round_mode = "rint"
    return (
        cur_rollback_quant_config["act_quant_type"],
        cur_rollback_quant_config["weight_quant_type"],
        cur_rollback_quant_config["scale_dtype"],
        cur_rollback_quant_config["per_token_scale_dtype"],
        round_mode,
    )
