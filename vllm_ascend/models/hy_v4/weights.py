# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream the text and DFly portions of the formal Hy4-FP8 checkpoint."""

from collections import defaultdict
from collections.abc import Iterable

import torch
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.hy_v4.nvidia.model import HYV4ForCausalLM
from vllm.models.hy_v4.weight_utils import HYV4_WEIGHTS_MAPPER

_DFLY = "model.dfly_layers."
_MAPPER = (
    HYV4ForCausalLM.hf_to_vllm_mapper
    | HYV4_WEIGHTS_MAPPER
    | WeightsMapper(
        orig_to_new_stacked={
            ".hidden_correction.gate_proj": (".hidden_correction.gate_up_proj", 0),
            ".hidden_correction.up_proj": (".hidden_correction.gate_up_proj", 1),
        },
    )
)


def skip_target_weight(name: str) -> bool:
    return name.startswith(("vit.", _DFLY))


def skip_draft_weight(name: str) -> bool:
    # Fixed-length speculation does not use the optional confidence predictor.
    return not name.startswith(_DFLY) or name.startswith(_DFLY + "confidence_head.")


def _select_weights(weights: Iterable[tuple[str, torch.Tensor]], draft: bool):
    # Shard filtering cannot remove unrelated tensors in mixed files.
    skip = skip_draft_weight if draft else skip_target_weight
    for name, tensor in weights:
        if skip(name):
            continue
        if draft:
            suffix = name.removeprefix(_DFLY)
            if suffix.partition(".")[0].isdigit():
                suffix = "layers." + suffix
            elif suffix.startswith("final_norm."):
                suffix = "norm." + suffix.removeprefix("final_norm.")
            name = "model." + suffix
        yield name, tensor


def _expected_parts(name: str, param: nn.Parameter) -> int:
    # One parameter may contain two stacked projections or a rank's full
    # expert bank. Quantized vLLM loads do not check partial parameters.
    if ".mlp.experts." in name:
        return param.shape[0] * (2 if ".w13_" in name else 1)
    return 2 if ".fused_qkv_a_proj." in name or ".gate_up_proj." in name else 1


def load_hy4_weights(
    module: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    draft: bool = False,
    expert_mapping: Iterable[tuple[str, str, int, str]] = (),
) -> set[str]:
    """Load individual block-FP8 projections and scales with the native TP/EP loaders."""
    params = dict(module.named_parameters())
    if draft:
        # The speculator binds both of these to the target after construction.
        params.pop("model.embed_tokens.weight", None)
        params.pop("lm_head.weight", None)
    experts = defaultdict(list)
    for target, source, expert_id, shard_id in expert_mapping:
        experts[source].append((target, expert_id, shard_id))

    seen: dict[str, set[tuple[int | None, str | int | None]]] = defaultdict(set)
    for name, weight in _MAPPER.apply(_select_weights(weights, draft)):
        if ".mlp.experts." in name:
            prefix, _, suffix = name.partition("experts.")
            projection, _, kind = suffix.rpartition(".")
            mapping = experts.get(f"experts.{projection}.")
            if not mapping:
                raise ValueError(f"Unrecognized Hy4 expert tensor {name}")
            for target, expert_id, shard_id in mapping:
                dest = prefix + target + kind
                param = params[dest]
                # The MoE loader owns the logical-to-local mapping. Ranks can
                # also receive nonlocal experts when EP filtering is disabled.
                if param.weight_loader(
                    param, weight, dest, shard_id=shard_id, expert_id=expert_id, return_success=True
                ):
                    seen[dest].add((expert_id, shard_id))
            continue
        if name not in params:
            raise ValueError(f"Unrecognized Hy4 tensor {name}")
        param = params[name]
        loader = getattr(param, "weight_loader", default_weight_loader)
        part = getattr(weight, "shard_id", None)
        if part is None:
            loader(param, weight)
        else:
            loader(param, weight, part)
        seen[name].add((None, part))

    missing = [
        f"{name} ({len(seen[name])}/{_expected_parts(name, param)})"
        for name, param in params.items()
        if len(seen[name]) != _expected_parts(name, param)
    ]
    if missing:
        raise ValueError(f"Incomplete Hy4 checkpoint, {len(missing)} parameters missing parts: {missing[:5]}")
    return set(seen)
