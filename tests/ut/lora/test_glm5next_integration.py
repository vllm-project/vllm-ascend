# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration with installed vLLM; CPU UT mocks do not establish NPU support."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.lora.layers import MergedColumnParallelLinearWithLoRA, ReplicatedLinearWithLoRA
from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.utils import get_supported_lora_modules
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
from vllm_ascend.models.glm5next.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration, Glm5NextModel
from vllm_ascend.ops.keypool import CANNKeyPoolOp, TritonFusedKeyPoolOp


@pytest.mark.parametrize(
    "option,error",
    [
        ("fully_sharded_loras", "fully sharded"),
        ("use_sequence_parallel_moe", "sequence parallelism"),
        ("prefill_context_parallel_size", "PCP=DCP=1"),
        ("decode_context_parallel_size", "PCP=DCP=1"),
    ],
)
def test_unsupported_token_layouts_fail_before_model_allocation(option, error):
    lora = SimpleNamespace(fully_sharded_loras=False)
    parallel = SimpleNamespace(
        use_sequence_parallel_moe=False, prefill_context_parallel_size=1, decode_context_parallel_size=1
    )
    target = lora if option == "fully_sharded_loras" else parallel
    setattr(target, option, True if option in {"fully_sharded_loras", "use_sequence_parallel_moe"} else 2)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace()), lora_config=lora, parallel_config=parallel
    )
    with (
        patch("vllm_ascend.models.glm5next.model._validate_supported_config"),
        pytest.raises(NotImplementedError, match=error),
    ):
        Glm5NextModel(vllm_config=config)


def test_glm53_exposes_packed_targets_and_both_vocabulary_modules():
    for cls in (Glm5NextForCausalLM, Glm5NextForConditionalGeneration):
        assert cls.supports_lora
        model = nn.Module()
        model.embedding_modules = cls.embedding_modules
        embedding = object.__new__(VocabParallelEmbedding)
        nn.Module.__init__(embedding)
        model.add_module("embed_tokens", embedding)
        supported = get_supported_lora_modules(model)
        assert {"embed_tokens", "lm_head"} <= set(supported)
        assert cls.packed_modules_mapping["gate_up_proj"] == ["gate_proj", "up_proj"]
        assert cls.packed_modules_mapping["in_proj_qkvbfg_a"] == [
            "q_proj",
            "k_proj",
            "v_proj",
            "b_proj",
            "f_a_proj",
            "g_a_proj",
        ]
        assert cls.packed_modules_mapping["wk_weights_proj"] == ["wk", "weights_proj"]


def test_multimodal_language_prefix_routes_the_lm_head_to_the_same_punica():
    model = object.__new__(Glm5NextForConditionalGeneration)
    mapping = model.get_mm_mapping()
    assert mapping.language_model == ["language_model"]
    punica = object()
    manager = SimpleNamespace(
        supports_mm=True, supported_modules_to_save=set(), punica_wrapper_mapping={mapping.language_model[0]: punica}
    )
    for name in ["language_model.model.embed_tokens", "language_model.lm_head"]:
        assert LoRAModelManager._get_punica_wrapper(manager, name) is punica


@pytest.mark.parametrize("key,head", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("topk", [False, True])
def test_packed_indexer_targets_and_inactive_slots(key, head, topk):
    dim, heads, width = 4, 3, 5
    x = torch.randn(3, width)
    projection = object.__new__(MergedColumnParallelLinearWithLoRA)
    nn.Module.__init__(projection)
    projection.n_slices, projection.tp_size = 2, 1
    projection.output_slices = (dim, heads)
    projection.lora_a_stacked = tuple(torch.zeros(2, 1, 2, width) for _ in range(2))
    projection.lora_b_stacked = tuple(torch.zeros(2, 1, size, 2) for size in (dim, heads))
    aa = [torch.randn(2, width) if active else None for active in (key, head)]
    bb = [torch.randn(size, 2) if active else None for active, size in zip((key, head), (dim, heads))]
    projection.set_lora(0, aa, bb)

    def add_lora(output, inputs, a, b, scale, slices):
        for out, left, right in zip(output.split(slices, -1), a, b):
            out.add_(inputs @ left[slot, 0].T @ right[slot, 0].T)

    projection.punica_wrapper = SimpleNamespace(no_lora=False, add_lora_linear=Mock(side_effect=add_lora))
    backend = SimpleNamespace(wk_weights_proj=projection, head_dim=dim, n_head=heads, _lora_key=key, _lora_head=head)
    for slot in (0, 1):
        dk, dw = Glm5NextKPoolIndexerBackend._lora_deltas(backend, x, topk)
        for i, (delta, enabled) in enumerate(((dk, key), (dw, head and topk))):
            if enabled:
                expected = x @ aa[i].T @ bb[i].T if slot == 0 else torch.zeros_like(delta)
                torch.testing.assert_close(delta, expected)
            else:
                assert delta is None
    projection.punica_wrapper.no_lora = True
    assert Glm5NextKPoolIndexerBackend._lora_deltas(backend, x, topk) == (None, None)
    assert projection.punica_wrapper.add_lora_linear.call_count == (2 if key or (head and topk) else 0)


class TupleLinear(nn.Linear):
    def forward(self, inputs):
        return super().forward(inputs), None


def test_sharded_query_projection_uses_row_offset_without_changing_punica():
    torch.manual_seed(5317)
    inputs = torch.randn(5, 6)
    a, b = torch.randn(1, 1, 2, 6), torch.randn(1, 1, 8, 2)
    projection = object.__new__(ReplicatedLinearWithLoRA)
    nn.Module.__init__(projection)
    projection.lora_a_stacked, projection.lora_b_stacked = (a,), (b,)
    projection.base_layer = TupleLinear(6, 8, bias=False)
    indices = torch.tensor([-1, -1, 0, 0, 0])
    seen = []

    def shrink(x, weights, output, row_indices, scale):
        seen.append(row_indices)
        output.copy_(x @ weights[0, 0].T)

    def expand(x, weights, output, row_indices, offset, width, add_inputs):
        seen.append(row_indices)
        output.add_(x @ weights[0, 0].T)

    projection.punica_wrapper = SimpleNamespace(
        no_lora=False, token_lora_indices=indices, bgmv_shrink=shrink, bgmv_expand_slice=expand
    )
    backend = object.__new__(Glm5NextKPoolIndexerBackend)
    nn.Module.__init__(backend)
    backend.wq_b = projection
    actual = backend._project_queries(inputs, 2, 5)
    expected = F.linear(inputs[2:5], projection.base_layer.weight) + (inputs[2:5] @ a[0, 0].T) @ b[0, 0].T
    torch.testing.assert_close(actual, expected)
    assert projection.punica_wrapper.token_lora_indices is indices
    assert len(seen) == 2
    assert all(value.storage_offset() == indices.storage_offset() + 2 and value.numel() == 3 for value in seen)


@pytest.mark.parametrize("fused", [False, True])
def test_key_delta_reaches_native_cache_path_without_changing_gates(fused):
    dim = 4
    hidden, delta = torch.randn(3, 5), torch.randn(3, dim)
    key = nn.Linear(5, dim, bias=False)
    gate, norm = torch.randn(dim, 5), nn.LayerNorm(dim)
    args = dict(
        head_dim=dim,
        pool_size=4,
        wk_weights_proj=key,
        compress_gate=gate,
        compress_ape=torch.zeros(4, dim),
        k_norm=norm,
    )
    write, compress, correct = Mock(), Mock(), Mock()
    fallback = CANNKeyPoolOp(
        **args,
        prepare_keypool_state=Mock(),
        key_pool=Mock(return_value=torch.ones(1, dim)),
        gather_retained_hidden=lambda x, idx: x[idx],
        write_keypool_caches=write,
    )
    op = TritonFusedKeyPoolOp(**args, fallback=fallback, fused_keypool_and_write_caches=compress)
    op.process_weights_after_loading()
    cache = SimpleNamespace(start_pos=None, keypool_state_table=None, keypool_start_offsets=None, query_start_loc=None)
    tail = SimpleNamespace(decode_query_bound=1, cann_inputs=SimpleNamespace(retained_indices=[0, 2]))
    module = SimpleNamespace(apply_keypool_lora=correct)
    with (
        patch.object(op, "is_eligible", return_value=fused),
        patch.dict("sys.modules", {"vllm_ascend.ops.triton.glm5_next_cann_keypool": module}),
    ):
        op.update_caches(hidden, torch.empty(1), torch.empty(1), None, cache, cache, tail, key_delta=delta)
    base, gates = key(hidden), F.linear(hidden, gate)
    if fused:
        torch.testing.assert_close(compress.call_args.args[0], torch.cat((base + delta, gates), dim=-1))
        correct.assert_not_called()
    else:
        torch.testing.assert_close(correct.call_args.args[2], norm(base + delta) - norm(base))
        torch.testing.assert_close(correct.call_args.args[3], gates)
        torch.testing.assert_close(write.call_args.args[2], norm(base + delta)[[0, 2]])
        torch.testing.assert_close(write.call_args.args[3], gates[[0, 2]])
