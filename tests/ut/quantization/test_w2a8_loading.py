# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed expert shard loading, precision ownership and validation on CPU."""
# ruff: noqa: F401, F811

from dataclasses import replace
from types import MappingProxyType
from types import SimpleNamespace as NS

import pytest
import torch

from tests.support.w2a8_loading_fixtures import (
    checkpoint_field,
    checkpoint_layer_spec,
    checkpoint_parameters,
    description,
    load_checkpoint_experts,
    load_is_w2a8_quant,
    modules,
)


@pytest.mark.parametrize(
    "config,expected",
    [
        (None, False),
        (object(), False),
        (NS(quant_description=None), False),
        (NS(quant_description=[("model_quant_type", "W2A8")]), False),
        (NS(quant_description={}), False),
        (NS(quant_description={"model_quant_type": "W8A8_FP8"}), False),
        (NS(quant_description={"model_quant_type": "W2A8"}), True),
        (NS(quant_description=MappingProxyType({"model_quant_type": "W2A8"})), True),
    ],
)
def test_w2a8_quant_predicate_accepts_mappings_only(config, expected):
    assert load_is_w2a8_quant()(config) is expected


@pytest.mark.parametrize("expert_id", [True, -1, 4, None, "0"])
def test_invalid_expert_id_rejected_before_parameter_access(modules, expert_id):
    scheme, _ = checkpoint_parameters(modules, checkpoint_layer_spec(modules))
    with pytest.raises(ValueError, match="Unknown W2A8 expert"):
        scheme.weight_loader(None, torch.empty(0), expert_id=expert_id)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_split_gate_up_bytes_and_local_expert_ownership(modules, world):
    spec = checkpoint_layer_spec(modules)
    visited = []
    for rank in range(world):
        config = NS(num_logical_experts=4, num_local_experts=4 // world, ep_size=world, ep_rank=rank)
        scheme, layer = checkpoint_parameters(modules, spec, config)
        load_checkpoint_experts(modules, scheme, layer)
        assert scheme.validate_loaded() == set(dict(layer.named_parameters()))
        visited.extend(expert for expert in spec.expert_ids if scheme.is_local_expert(expert))
        for name, param in layer.named_parameters():
            kind, quant_type, field, projection_spec = scheme.parameter_metadata[name]
            for expert, slot in scheme.parameter_experts[name].items():
                shards = ("w1", "w3") if kind == "gate_up" else ("w2",)
                shard_spec = (
                    replace(projection_spec, rows=projection_spec.rows // 2) if len(shards) == 2 else projection_spec
                )
                expected = [
                    modules.method.convert_expert_tensor(
                        field,
                        checkpoint_field(modules, shard_spec, quant_type, field, expert, shard),
                        shard_spec,
                        quant_type,
                    )
                    for shard in shards
                ]
                expected = torch.cat(expected) if len(shards) == 2 else expected[0]
                assert torch.equal(param[slot], expected)
    assert visited == list(spec.expert_ids)


@pytest.mark.parametrize("field", ["packed_indices", "codebooks", "out_dim_scale"])
def test_missing_gate_or_up_shard_is_rejected(modules, field):
    scheme, layer = checkpoint_parameters(modules, checkpoint_layer_spec(modules))
    load_checkpoint_experts(modules, scheme, layer, omit={(0, "w3", field)})
    with pytest.raises(ValueError, match="Incomplete W2A8.*w3"):
        scheme.process_weights_after_loading(layer)


@pytest.mark.parametrize("shard", ["w1", "w3", "w13", None])
def test_duplicate_fused_or_split_load_is_rejected(modules, shard):
    scheme, layer = checkpoint_parameters(modules, checkpoint_layer_spec(modules))
    spec = scheme.layer_spec.specs["gate_up"]
    value = checkpoint_field(modules, spec, "w2", "packed_indices")
    scheme.weight_loader(layer.w13_packed_indices, value, "experts.w13_packed_indices", "w13", 0, True)
    if shard in ("w1", "w3"):
        value = value[: value.shape[0] // 2]
    with pytest.raises(ValueError, match="Duplicate"):
        scheme.weight_loader(layer.w13_packed_indices, value, "experts.w13_packed_indices", shard, 0, True)


def test_remote_expert_load_returns_false_without_modification(modules):
    config = NS(num_logical_experts=4, num_local_experts=2, ep_size=2, ep_rank=1)
    scheme, layer = checkpoint_parameters(modules, checkpoint_layer_spec(modules), config)
    assert not hasattr(layer, "w13_packed_indices")
    param = layer.w13_weight
    before = param.clone()
    assert scheme.weight_loader(param, torch.empty(1), "unused", "w1", 0, True) is False
    assert torch.equal(param, before)
    assert scheme.loaded_experts["w13_weight"] == set()


@pytest.mark.parametrize(
    "fault", ["dtype", "shape", "scale_high_bits", "scale_low_bits", "scale_zero", "codebook_nan", "mxfp4_nan"]
)
def test_invalid_payload_does_not_mark_shard_loaded(modules, fault):
    scheme, layer = checkpoint_parameters(modules, checkpoint_layer_spec(modules))
    expert = 2 if fault == "mxfp4_nan" else 0
    quant = "mxfp4" if expert == 2 else "w2"
    field = "weight_scale" if expert == 2 else "codebooks" if fault == "codebook_nan" else "out_dim_scale"
    spec = replace(scheme.layer_spec.specs["gate_up"], rows=64)
    value = checkpoint_field(modules, spec, quant, field, expert)
    if fault == "dtype":
        value = value.view(torch.int64)
    elif fault == "shape":
        value = value[:-1]
    elif fault == "scale_high_bits":
        value.view(torch.int64)[0] |= 1 << 32
    elif fault == "scale_low_bits":
        value.view(torch.int64)[0] |= 1
    elif fault == "scale_zero":
        value.zero_()
    else:
        value.view(torch.uint8).flatten()[0] = 127 if fault == "codebook_nan" else 255
    param = getattr(layer, "w13_" + field)
    param.data.zero_()
    with pytest.raises(ValueError):
        scheme.weight_loader(param, value, "unused", "w1", expert, True)
    assert scheme.loaded_experts["w13_" + field] == set()
    assert not bool(param.any())


@pytest.mark.parametrize("fault", ["missing", "gate_up_mismatch", "reverse_mixed", "perm", "field_type"])
def test_metadata_rejects_unsupported_experts(modules, fault):
    metadata = description()
    prefix = "layers.0.ffn.experts.0."
    if fault == "missing":
        del metadata[prefix + "w3.codebooks"]
    elif fault in ("gate_up_mismatch", "reverse_mixed"):
        for projection in ("w1",) if fault == "gate_up_mismatch" else ("w1", "w3"):
            for field in ("packed_indices", "codebooks", "out_dim_scale"):
                del metadata[prefix + projection + "." + field]
            metadata[prefix + projection + ".weight"] = "W4A8_MXFP"
            metadata[prefix + projection + ".scale"] = "W4A8_MXFP"
    elif fault == "perm":
        metadata[prefix + "w1.perm"] = "FLOAT"
    else:
        metadata[prefix + "w1.codebooks"] = "FLOAT"
    config = NS(n_routed_experts=4, num_hidden_layers=1, hidden_size=128, moe_intermediate_size=64)
    with pytest.raises(ValueError):
        modules.method.build_w2a8_layer_spec(metadata, 0, config)


def runtime_config():
    return NS(
        model_config=NS(
            enforce_eager=False, dtype=torch.bfloat16, hf_config=NS(num_experts_per_tok=8, n_routed_experts=256)
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            data_parallel_size=4,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
            eplb_config=NS(num_redundant_experts=0),
        ),
        compilation_config=NS(
            cudagraph_mode=NS(name="FULL_DECODE_ONLY"),
            decode_cudagraph_capture_request_sizes=[1, 8, 16, 56],
            cudagraph_num_of_warmups=1,
        ),
        scheduler_config=NS(max_num_seqs=56, max_num_batched_tokens=1024),
        speculative_config=None,
        lora_config=None,
    )


def test_dp_graph_capacity_covers_concatenated_routes(modules):
    assert modules.method.w2a8_runtime_options(runtime_config()) == {"graph_enabled": True, "graph_row_capacity": 1792}


@pytest.mark.parametrize("fault", ["eplb", "dspark", "mixed", "capture", "warmup", "graph_mode"])
def test_unsupported_runtime_rejected_before_parameters(modules, fault):
    config = runtime_config()
    if fault == "eplb":
        config.parallel_config.enable_eplb = True
    elif fault == "dspark":
        config.speculative_config = NS()
    elif fault == "mixed":
        config.parallel_config.tensor_parallel_size = 2
    elif fault == "capture":
        config.compilation_config.decode_cudagraph_capture_request_sizes = [1, 8]
    elif fault == "warmup":
        config.compilation_config.cudagraph_num_of_warmups = 0
    else:
        config.compilation_config.cudagraph_mode.name = "FULL"
    with pytest.raises(ValueError):
        modules.method.w2a8_runtime_options(config)
