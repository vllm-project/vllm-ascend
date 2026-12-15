import functools
import os
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import LoRAConfig, set_current_vllm_config
from vllm.lora.layers import LoRAMapping
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext

from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    AscendMoELoRAContext,
    _assert_ascend_moe_lora_supported,
    _recover_moe_lora_routing_all2all,
    _recover_moe_lora_routing_allgather,
    all2all_lora_indices,
    assert_moe_lora_dp1_supported,
    has_collective_moe_lora,
    has_lora,
    has_moe_lora,
    moe_lora_apply_w2,
    moe_lora_apply_w13,
    postprocess_lora_indices,
    prepare_lora_indices,
    preprocess_lora_indices,
    reset_lora_indices,
    should_exchange_all2all_lora_indices,
    should_gather_allgather_lora_indices,
    should_use_unfused_quant_moe_for_lora,
    slice_local_lora_indices,
    sync_lora_context,
)
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.quantization.quant_type import QuantType


def _make_base_layer(*, num_local_experts=256, is_act_and_mul=True, shared_experts=None, use_ep=False, dp_size=1):
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            dp_size=dp_size,
            hidden_dim=4096,
            num_local_experts=num_local_experts,
            num_experts=num_local_experts,
            intermediate_size_per_partition=256,
            experts_per_token=8,
            moe_parallel_config=SimpleNamespace(
                tp_size=8, tp_rank=3, ep_rank=0, use_ep=use_ep, all2all_backend="flashinfer_all2allv"
            ),
            is_act_and_mul=is_act_and_mul,
        ),
        _shared_experts=shared_experts,
        expert_placement_strategy="linear",
    )


def test_ascend_fused_moe_lora_initializes_skipped_upstream_fields() -> None:
    shared_experts = torch.nn.Module()
    base_layer = _make_base_layer(shared_experts=shared_experts)

    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(base_layer)

    assert wrapper._lora_stream is None
    assert wrapper._events is None
    assert wrapper.enable_moe_shared_loras is False
    assert wrapper._shared_experts is shared_experts
    assert wrapper.n_slices == 256 * 3


def test_ascend_fused_moe_lora_omits_shared_experts_attr_when_absent() -> None:
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(_make_base_layer(is_act_and_mul=False))

    assert not hasattr(wrapper, "_shared_experts")
    assert wrapper._w13_slices == 1
    assert wrapper.n_slices == 256 * 2


def test_set_mapping_publishes_context_on_base_layer() -> None:
    base_layer = _make_base_layer()
    base_layer.set_lora_context = Mock()
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(base_layer)
    context = object()
    with (
        patch.object(BaseLayerWithLoRA, "set_mapping") as set_mapping,
        patch.object(wrapper, "_build_lora_context", return_value=context),
    ):
        wrapper.set_mapping("punica")

    set_mapping.assert_called_once_with(wrapper, "punica")
    base_layer.set_lora_context.assert_called_once_with(context)


def _make_upstream_lora_context() -> MoELoRAContext:
    return MoELoRAContext(**{field.name: Mock() for field in fields(MoELoRAContext) if field.init})


def test_build_lora_context_propagates_ep_flag() -> None:
    base_layer = _make_base_layer(use_ep=True)
    base_layer.moe_config.moe_parallel_config.ep_rank = 3
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper = AscendFusedMoEWithLoRA(base_layer)
    context = _make_upstream_lora_context()
    with patch.object(FusedMoEWithLoRA, "_build_lora_context", return_value=context):
        out = wrapper._build_lora_context()
    assert isinstance(out, AscendMoELoRAContext)
    assert all(getattr(out, field.name) is getattr(context, field.name) for field in fields(MoELoRAContext))
    assert out.use_ep is True and out.ep_rank == 3 and out.replicated_batch is True
    assert out.layer_lora_slots is wrapper._lora_slots and out.ep_lora_slots is wrapper._ep_lora_slots
    idx_fields = ("split_lora_indices", "permuted_lora_indices", "exchanged_lora_indices", "gathered_lora_indices")
    for field in idx_fields:
        setattr(out, field, torch.tensor([0]))
    reset_lora_indices(out)
    assert all(not hasattr(out, field) for field in idx_fields)


@pytest.mark.parametrize("wrapper_cls", [AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA])
@pytest.mark.parametrize(
    "use_ep",
    [False, True],
    ids=["without_ep", "with_ep"],
)
def test_moe_lora_rejects_round_robin_with_ep(wrapper_cls, use_ep) -> None:
    base_layer = _make_base_layer(use_ep=use_ep)
    base_layer.expert_placement_strategy = "round_robin"
    with (
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
        pytest.raises(ValueError, match=r"expert_placement_strategy='linear'.*--expert-placement-strategy linear")
        if use_ep
        else nullcontext(),
    ):
        wrapper_cls(base_layer)


@pytest.mark.parametrize("wrapper_cls", [AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA])
def test_moe_lora_allows_round_robin_resolved_to_linear(wrapper_cls) -> None:
    vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(expert_placement_strategy="round_robin"))
    base_layer = _make_base_layer()
    moe_config = base_layer.moe_config
    moe_config.moe_parallel_config = replace(
        FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=2, all2all_backend="flashinfer_all2allv"
    )
    expert_map = ExpertMapManager(
        max_num_batched_tokens=16,
        top_k=moe_config.experts_per_token,
        global_num_experts=moe_config.num_experts,
        num_redundant_experts=0,
        num_expert_group=1,
        moe_parallel_config=moe_config.moe_parallel_config,
        placement_strategy=vllm_config.parallel_config.expert_placement_strategy,
        enable_eplb=False,
    )
    assert expert_map.placement_strategy == "linear"

    moe_config.num_local_experts = expert_map.local_num_experts
    base_layer.expert_placement_strategy = expert_map.placement_strategy
    with (
        set_current_vllm_config(vllm_config),
        patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
        patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
    ):
        wrapper_cls(base_layer)


def test_moe_lora_apply_uses_adapter_enabled() -> None:
    punica_wrapper = Mock()
    context = SimpleNamespace(
        punica_wrapper=punica_wrapper,
        w13_lora_a_stacked="w13_a",
        w13_lora_b_stacked="w13_b",
        w2_lora_a_stacked="w2_a",
        w2_lora_b_stacked="w2_b",
        adapter_enabled="all_enabled",
        split_lora_indices=torch.tensor([0]),
        permuted_lora_indices=torch.tensor([0]),
        exchanged_lora_indices=torch.tensor([0]),
    )
    routing = (torch.tensor([0]), torch.tensor([0]))

    moe_lora_apply_w13(
        context,
        gate_up_out="gate_up_out",
        hidden_states="hidden_states",
        lora_routing=routing,
    )
    moe_lora_apply_w2(
        context,
        down_out="down_out",
        silu_out="silu_out",
        lora_routing=routing,
    )

    calls = punica_wrapper.add_lora_fused_moe.call_args_list
    assert calls[0].kwargs["adapter_enabled"] == "all_enabled"
    assert calls[1].kwargs["adapter_enabled"] == "all_enabled"
    assert not hasattr(context, "split_lora_indices")
    assert not hasattr(context, "permuted_lora_indices")
    assert not hasattr(context, "exchanged_lora_indices")


def test_moe_lora_apply_skips_empty_ep_rank() -> None:
    punica_wrapper = Mock()
    context = SimpleNamespace(punica_wrapper=punica_wrapper)
    empty = (torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))

    moe_lora_apply_w13(context, gate_up_out="g", hidden_states="h", lora_routing=empty)
    moe_lora_apply_w2(context, down_out="d", silu_out="s", lora_routing=empty)

    punica_wrapper.add_lora_fused_moe.assert_not_called()


def test_allgather_routing_preserves_multi_adapter_and_base_mapping() -> None:
    context = SimpleNamespace(
        top_k=2,
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([0, -1, 1])),
    )
    topk_ids = torch.tensor([[1, 0], [0, 1], [1, 1]])
    # Original flat rows [0..5] land at these expert-sorted positions.
    expanded_row_idx = torch.tensor([2, 0, 1, 3, 4, 5])

    expert_ids, lora_slots = _recover_moe_lora_routing_allgather(context, expanded_row_idx, topk_ids)

    assert torch.equal(expert_ids, torch.tensor([0, 0, 1, 1, 1, 1]))
    assert torch.equal(lora_slots, torch.tensor([0, -1, 0, -1, 1, 1]))


def test_all2all_routing_uses_local_experts_and_exchanged_adapters() -> None:
    context = SimpleNamespace(
        local_num_experts=3,
        exchanged_lora_indices=torch.tensor([1, -1, 0, 2]),
    )

    expert_ids, lora_slots = _recover_moe_lora_routing_all2all(
        context,
        group_list=torch.tensor([2, 0, 2]),
    )

    assert torch.equal(expert_ids, torch.tensor([0, 0, 2, 2]))
    assert torch.equal(lora_slots, torch.tensor([1, -1, 0, 2]))


def test_all2all_routing_requires_exchanged_indices() -> None:
    with pytest.raises(AssertionError, match="exchanged_lora_indices"):
        _recover_moe_lora_routing_all2all(SimpleNamespace(local_num_experts=1), group_list=torch.tensor([1]))


def test_all2all_routing_rejects_misaligned_metadata() -> None:
    context = SimpleNamespace(
        local_num_experts=2,
        exchanged_lora_indices=torch.tensor([0]),
    )
    with pytest.raises(AssertionError, match="misaligned"):
        _recover_moe_lora_routing_all2all(context, group_list=torch.tensor([1, 1]))


def test_has_lora_follows_batch_metadata() -> None:
    assert not has_lora(None)
    assert not has_lora(SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=True)))
    assert has_lora(SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=False)))


def test_reset_lora_indices_drops_only_present_fields() -> None:
    context = SimpleNamespace(split_lora_indices=1, gathered_lora_indices=2, extra=3)
    reset_lora_indices(context)
    assert not hasattr(context, "split_lora_indices")
    assert not hasattr(context, "gathered_lora_indices")
    assert context.extra == 3


def test_prepare_lora_indices_pads_inactive_slots() -> None:
    context = SimpleNamespace(punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([3, 1, 0, 9, 9])))
    prepare_lora_indices(context, num_tokens=3, pad_size=2, tp_size=1, tp_rank=0)
    assert torch.equal(context.split_lora_indices, torch.tensor([3, 1, 0, -1, -1]))


def test_prepare_lora_indices_tp_splits_local_rank() -> None:
    context = SimpleNamespace(punica_wrapper=SimpleNamespace(token_lora_indices=torch.arange(8)))
    prepare_lora_indices(context, num_tokens=8, pad_size=0, tp_size=4, tp_rank=2)
    assert torch.equal(context.split_lora_indices, torch.tensor([4, 5]))


def test_preprocess_lora_indices_skips_missing_split() -> None:
    context = SimpleNamespace()
    preprocess_lora_indices(
        context,
        topk_ids=torch.zeros(2, 2, dtype=torch.long),
        reversed_permutation_mapping=torch.arange(4),
    )
    assert not hasattr(context, "permuted_lora_indices")


def test_preprocess_lora_indices_repeats_and_permutes() -> None:
    context = SimpleNamespace(split_lora_indices=torch.tensor([0, 1]))
    reversed_mapping = torch.tensor([2, 0, 3, 1])
    preprocess_lora_indices(context, topk_ids=torch.zeros(2, 2), reversed_permutation_mapping=reversed_mapping)
    assert torch.equal(context.permuted_lora_indices, torch.tensor([0, 1, 0, 1]))


def test_postprocess_lora_indices_skips_missing_exchange() -> None:
    context = SimpleNamespace()
    postprocess_lora_indices(context, reversed_permutation_mapping=torch.arange(2))
    assert not hasattr(context, "exchanged_lora_indices")


def test_postprocess_lora_indices_reorders_exchanged_slots() -> None:
    context = SimpleNamespace(exchanged_lora_indices=torch.tensor([10, 20, 30, 40]))
    postprocess_lora_indices(context, reversed_permutation_mapping=torch.tensor([2, 0, 3, 1]))
    assert torch.equal(context.exchanged_lora_indices, torch.tensor([20, 40, 10, 30]))


def test_all2all_lora_indices_skips_missing_permuted() -> None:
    context = SimpleNamespace()
    all2all_lora_indices(context, output_splits=None, input_splits=None, ep_group=None)
    assert not hasattr(context, "exchanged_lora_indices")


def test_all2all_lora_indices_restores_dtype_after_exchange() -> None:
    context = SimpleNamespace(permuted_lora_indices=torch.tensor([1, 2], dtype=torch.int32))
    exchanged = torch.tensor([7, 8], dtype=torch.int64)
    handle = Mock()
    with patch(
        "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
        return_value=(None, exchanged, handle),
    ) as all_to_all:
        all2all_lora_indices(context, output_splits="out", input_splits="in", ep_group="ep")

    all_to_all.assert_called_once_with(context.permuted_lora_indices, "out", "in", "ep")
    handle.wait.assert_called_once()
    assert torch.equal(context.exchanged_lora_indices, torch.tensor([7, 8], dtype=torch.int32))
    assert context.exchanged_lora_indices.dtype == torch.int32


def test_sync_lora_context_updates_available_setters() -> None:
    comm = SimpleNamespace()
    comm.set_lora_context = Mock()
    quant = SimpleNamespace()
    quant.set_lora_context = Mock()
    extra = SimpleNamespace(moe_comm_method=object())
    with patch("vllm_ascend.lora.fused_moe._EXTRA_CTX", extra):
        sync_lora_context(object(), "ctx")
    extra.moe_comm_method = comm
    with patch("vllm_ascend.lora.fused_moe._EXTRA_CTX", extra):
        sync_lora_context(quant, "ctx")
    comm.set_lora_context.assert_called_once_with("ctx")
    quant.set_lora_context.assert_called_once_with("ctx")


def test_assert_rejects_eplb_and_fused_mc2() -> None:
    with (
        patch(
            "vllm_ascend.lora.fused_moe.get_current_vllm_config_or_none",
            return_value=SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True)),
        ),
        pytest.raises(AssertionError, match="incompatible with EPLB"),
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=None))
    with (
        patch("vllm_ascend.lora.fused_moe.get_current_vllm_config_or_none", return_value=None),
        patch(
            "vllm_ascend.lora.fused_moe.get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=1),
        ),
        pytest.raises(AssertionError, match="FusedMC2"),
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=None))


def test_assert_warns_once_for_shared_experts() -> None:
    with (
        patch(
            "vllm_ascend.lora.fused_moe.get_ascend_config",
            return_value=SimpleNamespace(enable_fused_mc2=0),
        ),
        patch("vllm_ascend.lora.fused_moe.logger.warning_once") as warn,
    ):
        _assert_ascend_moe_lora_supported(SimpleNamespace(_shared_experts=object()))
    warn.assert_called_once()
    assert "shared_experts" in warn.call_args.args[0]


@pytest.mark.parametrize(
    ("index_mapping", "expected_no_lora"),
    [((0, 0), True), ((0, 1), False), ((2, 0), False)],
)
def test_decode_metadata_refreshes_no_lora(index_mapping, expected_no_lora) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    mapping = SimpleNamespace(index_mapping=index_mapping)
    wrapper._single_lora_mask = None
    with patch.object(PunicaWrapperBase, "update_metadata"):
        wrapper.update_metadata(mapping, [], 2, 100)
    assert wrapper.no_lora is expected_no_lora


def test_single_lora_mask_follows_token_mapping() -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._token_lora_indices = torch.tensor([0, -1, 0, -1])
    wrapper._single_lora_mask = torch.empty(4, 1, dtype=torch.bfloat16)
    wrapper.indices_len = [4, 0, 0, 0]
    mapping = SimpleNamespace(is_prefill=False, index_mapping=[1, 0, 1, 0])
    with patch.object(PunicaWrapperBase, "_update_base_metadata"):
        wrapper.update_metadata(mapping, [], 1, 100)
    torch.testing.assert_close(
        wrapper._single_lora_mask,
        torch.tensor([[1], [0], [1], [0]], dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("use_buffer", [False, True])
def test_add_lora_linear_skips_no_lora_batch(use_buffer: bool) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.no_lora = True
    wrapper._wrapper_id = 0
    wrapper.add_shrink = Mock()
    wrapper.add_expand = Mock()
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    y = torch.randn(2, 5, dtype=torch.bfloat16)
    original = y.clone()
    lora_a = (torch.randn(1, 1, 2, 4, dtype=torch.bfloat16),)
    lora_b = (torch.randn(1, 1, 5, 2, dtype=torch.bfloat16),)
    buffer = (torch.empty(2, 2, dtype=torch.float32),) if use_buffer else None

    with patch("vllm_ascend.lora.punica_npu.lora_linear") as linear:
        wrapper.add_lora_linear(y, x, lora_a, lora_b, 1.0, (5,), buffer=buffer)

    linear.assert_not_called()
    wrapper.add_shrink.assert_not_called()
    wrapper.add_expand.assert_not_called()
    torch.testing.assert_close(y, original)


@pytest.mark.parametrize("add_inputs", [True, False])
def test_packed_single_lora_matmul(add_inputs: bool) -> None:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._single_lora_mask = torch.tensor([[1], [0], [1]], dtype=torch.bfloat16)
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    y = torch.randn(3, 5, dtype=torch.bfloat16)
    original = y.clone()
    lora_a = tuple(torch.randn(1, 1, 2, 4, dtype=torch.bfloat16) for _ in range(2))
    lora_b = (
        torch.randn(1, 1, 3, 2, dtype=torch.bfloat16),
        torch.randn(1, 1, 2, 2, dtype=torch.bfloat16),
    )
    packed_a = torch.cat(lora_a, dim=2)
    packed_b = torch.zeros(1, 1, 4, 5, dtype=torch.bfloat16)
    packed_b[0, 0, :2, :3] = lora_b[0][0, 0].T
    packed_b[0, 0, 2:, 3:] = lora_b[1][0, 0].T

    wrapper._lora_linear_matmul(y, x, lora_a, lora_b, 0.5, (3, 2), packed_a, packed_b, add_inputs)
    delta = (x @ packed_a[0, 0].T).mul(wrapper._single_lora_mask)
    expected = delta.mul(0.5) @ packed_b[0, 0]
    if add_inputs:
        expected.add_(original)
    torch.testing.assert_close(y, expected)


_LORA_MODULES = (
    "vllm_ascend.lora.lora_ops",
    "vllm_ascend.lora.fused_moe",
    "vllm_ascend.lora.utils",
    "vllm_ascend.lora.punica_npu",
    "vllm_ascend.lora.quant_moe",
)


def _run_fresh_python(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


@functools.lru_cache(maxsize=1)
def _has_importable_real_torch_npu() -> bool:
    result = _run_fresh_python("import torch_npu")
    return result.returncode == 0


@pytest.mark.parametrize("module_name", _LORA_MODULES)
def test_lora_modules_import_without_preloading_ops_cpu_stub(module_name: str) -> None:
    """CPU-stubbed fresh-process import must not cycle through vllm_ascend.ops."""
    code = """
        import importlib, importlib.util, sys, types

        stub = types.ModuleType("torch_npu")
        stub.__spec__ = importlib.util.spec_from_loader("torch_npu", loader=None)
        stub.__path__ = []
        sys.modules["torch_npu"] = stub

        assert "vllm_ascend.ops" not in sys.modules
        importlib.import_module(sys.argv[1])
        assert "vllm_ascend.ops" not in sys.modules
    """
    result = _run_fresh_python(code, module_name)
    assert result.returncode == 0, f"Failed importing {module_name} with CPU stub:\n{result.stderr}"


@pytest.mark.parametrize("module_name", _LORA_MODULES)
def test_lora_modules_import_without_preloading_ops_real_torch_npu(module_name: str) -> None:
    """Real-torch_npu fresh-process import must not cycle through vllm_ascend.ops."""
    if not _has_importable_real_torch_npu():
        pytest.skip("real torch_npu runtime is unavailable")
    code = """
        import importlib, sys

        assert "vllm_ascend.ops" not in sys.modules
        importlib.import_module(sys.argv[1])
        assert "vllm_ascend.ops" not in sys.modules
    """
    result = _run_fresh_python(code, module_name)
    assert result.returncode == 0, f"Failed importing {module_name} with real torch_npu:\n{result.stderr}"


def test_lora_deferred_imports_usable_after_standalone_import_and_ops_init() -> None:
    """Standalone LoRA import -> ops init -> deferred-import entry points stay usable."""
    code = """
        import importlib.util, sys, types
        from types import SimpleNamespace
        from unittest.mock import MagicMock, Mock, patch

        def _stub_mod(name, is_pkg=False):
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.util.spec_from_loader(name, loader=None)
            if is_pkg:
                mod.__path__ = []
            sys.modules[name] = mod
            return mod

        torch_npu = _stub_mod("torch_npu", is_pkg=True)
        torch_npu.npu = MagicMock()
        torch_npu._C = MagicMock()
        torch_npu.float4_e2m1fn_x2 = 296
        torch_npu.hifloat8 = 290
        torch_npu.float8_e8m0fnu = 293
        sys.modules["torch_npu._C"] = torch_npu._C
        sys.modules["torch_npu._C._distributed_c10d"] = torch_npu._C._distributed_c10d

        acl = _stub_mod("acl", is_pkg=True)
        acl.rt = _stub_mod("acl.rt")
        acl.rt.memcpy = MagicMock()

        for mod_name in ("fla_npu", "fla_npu.ops", "fla_npu.ops.ascendc"):
            _stub_mod(mod_name, is_pkg=True)

        triton_runtime = MagicMock()
        triton_runtime.driver.active.utils.get_device_properties.return_value = {
            "num_aic": 8,
            "num_vectorcore": 8,
        }
        sys.modules["triton.runtime"] = triton_runtime

        build_info = _stub_mod("vllm_ascend._build_info")
        build_info.__device_type__ = "A2"

        import torch

        torch.npu = MagicMock()
        torch.npu.is_available = MagicMock(return_value=False)
        torch.npu.current_device = MagicMock(return_value="cpu")
        torch.npu.current_stream = MagicMock(return_value=SimpleNamespace(record_event=Mock(return_value=object())))
        sys.modules["torch.npu"] = torch.npu
        torch.version.cann = None

        assert "vllm_ascend.ops" not in sys.modules

        # 1. Standalone LoRA imports must not pull in vllm_ascend.ops.
        import vllm_ascend.lora.fused_moe as lora_fused_moe
        import vllm_ascend.lora.punica_npu  # noqa: F401
        import vllm_ascend.lora.quant_moe as lora_quant_moe
        import vllm_ascend.lora.utils as lora_utils

        assert "vllm_ascend.ops" not in sys.modules

        # 2. Initialize vllm_ascend.ops after standalone LoRA imports.
        import vllm_ascend.ops  # noqa: F401

        assert "vllm_ascend.ops" in sys.modules

        # 3. Exercise deferred-import entry points with device kernels mocked.
        ctx = SimpleNamespace(permuted_lora_indices=torch.tensor([1, 2], dtype=torch.int32))
        exchanged = torch.tensor([7, 8], dtype=torch.int64)
        handle = Mock()
        with patch(
            "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
            return_value=(None, exchanged, handle),
        ) as mock_a2a:
            lora_fused_moe.all2all_lora_indices(ctx, output_splits="out", input_splits="in", ep_group="ep")
        mock_a2a.assert_called_once()
        handle.wait.assert_called_once()
        assert torch.equal(ctx.exchanged_lora_indices, torch.tensor([7, 8], dtype=torch.int32))

        from vllm_ascend.ops.linear import AscendQKVParallelLinear

        fake_qkv = object.__new__(AscendQKVParallelLinear)
        assert (
            lora_utils.AscendMergedQKVParallelLinearWithLoRA.can_replace_layer(
                source_layer=fake_qkv,
                lora_config=SimpleNamespace(max_loras=1, fully_sharded_loras=False),
                packed_modules_list=["q_proj", "k_proj", "v_proj"],
                model_config=None,
            )
            is True
        )

        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        gate_up = torch.randn(2, 6)
        with patch("vllm_ascend.ops.activation.AscendSwigluOAIAndMul.swiglu_oai_forward", return_value="oai") as oai:
            assert lora_quant_moe._apply_moe_activation(gate_up, MoEActivation.SWIGLUOAI, 0.0, 1.0, 0.0) == "oai"
            oai.assert_called_once_with(gate_up)
        with patch(
            "vllm_ascend.ops.activation.AscendSwigluStepAndMul.swiglustep_forward",
            return_value="step",
        ) as step:
            assert lora_quant_moe._apply_moe_activation(gate_up, MoEActivation.SWIGLUSTEP, 0.0, 1.0, 0.0) == "step"
            step.assert_called_once()

        from vllm_ascend.ascend_forward_context import MoECommType
        from vllm_ascend.device.device_op import DeviceOperator
        from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEWeights
        from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
        from vllm_ascend.ops.fused_moe.dataclass.moe_quant import MoEQuantParams
        from vllm_ascend.quantization.quant_type import QuantType

        mlp_input = MoEMlpComputeInput(
            hidden_states=torch.randn(2, 4, dtype=torch.bfloat16),
            group_list=torch.tensor([1, 1], dtype=torch.int64),
            group_list_type=1,
            dynamic_scale=None,
            topk_scales=None,
            weights=MoEWeights(
                w1=[torch.ones(1, 4, 6, dtype=torch.int8)],
                w2=[torch.ones(1, 3, 4, dtype=torch.int8)],
                w1_scale=[torch.ones(1, 6)],
                w2_scale=[torch.ones(1, 4, dtype=torch.bfloat16)],
            ),
            quant=MoEQuantParams(quant_type=QuantType.W8A8),
            fusion=True,
            activation="silu",
            expanded_row_idx=torch.tensor([0, 1], dtype=torch.int32),
            topk_ids=torch.tensor([[0], [1]], dtype=torch.int32),
            lora_context=SimpleNamespace(use_ep=False),
        )
        down_out = torch.randn(2, 4, dtype=torch.bfloat16)
        with (
            patch("vllm_ascend.lora.quant_moe._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)),
            patch.object(
                DeviceOperator,
                "npu_dynamic_quant",
                side_effect=[
                    (torch.ones(2, 4, dtype=torch.int8), torch.ones(2)),
                    (torch.ones(2, 3, dtype=torch.int8), torch.ones(2)),
                ],
            ) as mock_dq,
            patch(
                "vllm_ascend.lora.quant_moe.torch_npu.npu_grouped_matmul",
                return_value=[torch.randn(2, 6, dtype=torch.bfloat16)],
                create=True,
            ),
            patch(
                "vllm_ascend.lora.quant_moe._apply_moe_activation",
                return_value=torch.randn(2, 3, dtype=torch.bfloat16),
            ),
            patch.object(DeviceOperator, "npu_grouped_matmul_gmm2", return_value=down_out) as mock_gmm2,
            patch(
                "vllm_ascend.lora.quant_moe._recover_moe_lora_routing_allgather",
                return_value=(torch.tensor([0, 1]), torch.tensor([0, 1])),
            ),
            patch("vllm_ascend.lora.quant_moe.moe_lora_apply_w13"),
            patch("vllm_ascend.lora.quant_moe.moe_lora_apply_w2"),
        ):
            out, _ = lora_quant_moe.quant_apply_mlp_with_moe_lora(mlp_compute_input=mlp_input)
        assert out is down_out
        assert mock_dq.call_count == 2
        mock_gmm2.assert_called_once()
    """
    result = _run_fresh_python(code)
    assert result.returncode == 0, f"Deferred-import transition failed:\n{result.stderr}"


_FM = "vllm_ascend.lora.fused_moe"


def _lctx(no_lora=False, active=None, loaded=None, ep_slots=None, use_ep=True, rep=True, **kw):
    pw = SimpleNamespace(no_lora=no_lora, active_lora_slots=set() if active is None else active)
    if "token_lora_indices" in kw:
        pw.token_lora_indices = kw.pop("token_lora_indices")
    return SimpleNamespace(
        punica_wrapper=pw,
        layer_lora_slots=set() if loaded is None else loaded,
        ep_lora_slots=ep_slots,
        use_ep=use_ep,
        replicated_batch=rep,
        **kw,
    )


def test_moe_lora_predicates_dp_guards_and_can_replace_layer() -> None:
    for act, load, exp in (({0}, {0}, True), ({1}, {0}, False), ({1}, set(), False)):
        assert has_moe_lora(_lctx(False, act, load)) is exp
    assert not has_moe_lora(_lctx(True, set(), {0}))
    assert_moe_lora_dp1_supported(1)
    with (
        patch(f"{_FM}.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
        patch(f"{_FM}._get_lora_device", return_value=torch.device("cpu")),
        pytest.raises(NotImplementedError, match="data_parallel_size > 1"),
    ):
        AscendFusedMoEWithLoRA(_make_base_layer(dp_size=2, use_ep=True))

    t1 = torch.tensor([0])
    dp2 = _lctx(
        False,
        {0},
        {0},
        rep=False,
        top_k=1,
        local_num_experts=1,
        token_lora_indices=t1,
        gathered_lora_indices=t1,
        exchanged_lora_indices=t1,
    )
    for fn, args in (
        (has_moe_lora, (dp2,)),
        (should_exchange_all2all_lora_indices, (dp2, QuantType.W8A8)),
        (should_gather_allgather_lora_indices, (dp2,)),
        (should_use_unfused_quant_moe_for_lora, (dp2, QuantType.W4A8)),
        (lambda c: slice_local_lora_indices(c, num_tokens=2), (dp2,)),
        (_recover_moe_lora_routing_allgather, (dp2, t1, torch.tensor([[0]]))),
        (_recover_moe_lora_routing_all2all, (dp2, torch.tensor([1]))),
    ):
        with pytest.raises(NotImplementedError, match="data_parallel_size > 1"):
            fn(*args)

    moe_cls, cfg = (
        maybe_get_oot_by_class(MoERunner),
        LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16),
    )
    for dp_size, expected in ((1, True), (2, False)):
        layer = object.__new__(moe_cls)
        torch.nn.Module.__init__(layer)
        layer.moe_config = SimpleNamespace(dp_size=dp_size)
        assert AscendFusedMoEWithLoRA.can_replace_layer(layer, cfg, ["w1", "w3"], None) is expected
        assert AscendFusedMoE3DWithLoRA.can_replace_layer(layer, cfg, ["w13"], None) is expected


def test_all2all_unfused_allgather_slicing_and_ep_routing() -> None:
    for ctx, qt, ee, eu, eg in (
        (None, None, False, False, False),
        (_lctx(True, set(), set()), QuantType.W4A8, False, False, False),
        (_lctx(True, set(), {0}), QuantType.W4A8, False, True, True),
        (_lctx(True, set(), {0}), QuantType.W4A8MXFP, False, False, True),
        (_lctx(False, {0}, {0}), QuantType.W8A8, True, True, True),
    ):
        assert should_exchange_all2all_lora_indices(ctx, quant_type=qt) is ee
        assert should_gather_allgather_lora_indices(ctx) is eg
        if qt is not None:
            assert should_use_unfused_quant_moe_for_lora(ctx, qt) is eu
    with (
        patch(f"{_FM}.is_forward_context_available", return_value=True),
        patch(f"{_FM}.get_forward_context", return_value=SimpleNamespace(capturing=True)),
    ):
        empty_c = _lctx(True, set(), set())
        assert should_use_unfused_quant_moe_for_lora(empty_c, QuantType.W4A8)
        assert should_gather_allgather_lora_indices(empty_c)

    z = torch.empty((0,), dtype=torch.long)
    e_ctx = SimpleNamespace(
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([0])),
        split_lora_indices=z,
        exchanged_lora_indices=z,
    )
    prepare_lora_indices(e_ctx, num_tokens=3, pad_size=1, tp_size=1, tp_rank=0)
    assert e_ctx.split_lora_indices.tolist() == [0, -1, -1, -1]
    e_ctx.split_lora_indices = z
    with patch(f"{_FM}.torch.argsort") as m_sort:
        preprocess_lora_indices(e_ctx, topk_ids=torch.empty((0, 2), dtype=torch.long), reversed_permutation_mapping=z)
        postprocess_lora_indices(e_ctx, reversed_permutation_mapping=z)
    m_sort.assert_not_called()
    w2_ctx = SimpleNamespace(punica_wrapper=Mock(), split_lora_indices=torch.tensor([0]))
    moe_lora_apply_w2(w2_ctx, down_out=torch.empty((0, 4)), silu_out=torch.empty((0, 4)), lora_routing=(z, z))
    assert not hasattr(w2_ctx, "split_lora_indices") and not w2_ctx.punica_wrapper.add_lora_fused_moe.called

    ep_e, ep_l = _recover_moe_lora_routing_allgather(
        _lctx(ep_rank=1, local_num_experts=2, top_k=2, gathered_lora_indices=torch.tensor([-1, -1, 0, 1])),
        torch.tensor([-1, 0, 1, -1, 2, -1, 3, 4], dtype=torch.int32),
        torch.tensor([[0, 2], [3, 1], [2, 0], [3, 2]]),
    )
    assert ep_e[:5].tolist() == [0, 1, 0, 1, 0] and ep_l.tolist() == [-1, -1, 0, 1, 1, -1, -1, -1]


def _ep_slot_wrappers() -> list[AscendFusedMoEWithLoRA]:
    wrappers = []
    with (
        patch(f"{_FM}._assert_ascend_moe_lora_supported"),
        patch(f"{_FM}._get_lora_device", return_value=torch.device("cpu")),
    ):
        for rank in (0, 1):
            base = _make_base_layer(use_ep=True)
            base.moe_config.moe_parallel_config.ep_rank = rank
            base.set_lora_context = Mock()
            wrappers.append(AscendFusedMoEWithLoRA(base))
    return wrappers


def test_ep_partial_expert_lora_sync_and_punica_bounds() -> None:
    w0, w1 = _ep_slot_wrappers()
    reduced: list[list[int]] = []

    def _ar(t, op=None, group=None):
        reduced.append(t.tolist())
        t[0] = 1 if len(reduced) <= 2 else 0
        t[1] = 0

    with (
        patch.object(FusedMoEWithLoRA, "reset_lora", autospec=True),
        patch.object(FusedMoEWithLoRA, "set_lora", autospec=True, side_effect=lambda s, i, _a, _b: s.reset_lora(i)),
        patch(f"{_FM}.torch.distributed.is_initialized", return_value=True),
        patch(f"{_FM}.get_ep_group", return_value=SimpleNamespace(world_size=2, cpu_group="ep_cpu", device_group=None)),
        patch(f"{_FM}.torch.distributed.all_reduce", side_effect=_ar) as m_ar,
    ):
        w0.set_lora(0, [], [])
        w1.reset_lora(0)
        assert (
            m_ar.call_count == 2
            and reduced[:2] == [[1, 0], [0, 0]]
            and w0._lora_slots == {0}
            and not w1._lora_slots
            and w0._ep_lora_slots == w1._ep_lora_slots == {0}
        )
        w0.reset_lora(0)
        w1.reset_lora(0)
        assert m_ar.call_count == 4 and not w0._ep_lora_slots and not w1._ep_lora_slots

    r1 = _lctx(False, {0}, set(), {0}, token_lora_indices=torch.tensor([0, -1], dtype=torch.long))
    assert (
        not has_moe_lora(r1)
        and has_collective_moe_lora(r1)
        and should_use_unfused_quant_moe_for_lora(r1, QuantType.W4A8)
    )
    assert slice_local_lora_indices(r1, num_tokens=2).tolist() == [0, -1]

    pw = object.__new__(PunicaWrapperNPU)
    PunicaWrapperBase.__init__(pw, 8, 4, torch.device("cpu"))
    pw._single_lora_mask, pw.bgmv_shrink, pw.bgmv_expand_slice = None, Mock(), Mock()
    pw.update_metadata(LoRAMapping((0, 7, 0), (0, 7, 0), is_prefill=False), [7, 11], 2, 100)
    assert pw.active_lora_slots == {0} and not pw.no_lora
    pw.add_lora_fused_moe(
        torch.zeros(4, 1),
        torch.ones(4, 1),
        (torch.ones(2, 4, 1, 1),),
        (torch.ones(2, 4, 1, 1),),
        expert_ids=torch.tensor([4, -1, 3, 0]),
        token_lora_mapping=torch.tensor([0, 1, 1, 2]),
        adapter_enabled=torch.ones(2, dtype=torch.bool),
    )
    assert pw.bgmv_shrink.call_args.args[3].tolist() == [-1, -1, 7, -1]


def test_ep_lora_slot_sync_rolls_back_without_deadlock_on_single_rank_error() -> None:
    import threading

    wrappers = _ep_slot_wrappers()
    for w in wrappers:
        w._mock_weight_slot = {0: 0}

    barrier = threading.Barrier(2, timeout=5.0)
    pending: list[torch.Tensor] = []
    lock = threading.Lock()
    collective_calls = 0

    def _two_rank_max(tensor: torch.Tensor, op=None, group=None) -> None:
        nonlocal collective_calls
        with lock:
            pending.append(tensor)
            collective_calls += 1
        leader = barrier.wait()
        if leader == 0:
            merged = torch.maximum(pending[0], pending[1])
            pending[0].copy_(merged)
            pending[1].copy_(merged)
            pending.clear()
        barrier.wait()

    def _fake_reset(self, index: int) -> None:
        self._mock_weight_slot[index] = 0

    def _fake_set(self, index: int, lora_a, lora_b) -> None:
        self.reset_lora(index)
        self._mock_weight_slot[index] = 1
        if lora_a == "corrupt":
            raise ValueError("malformed local expert tensor")

    def _run_pair(fn0, fn1) -> list[Exception | None]:
        errors: list[Exception | None] = [None, None]

        def _worker(idx: int, fn) -> None:
            try:
                fn()
            except Exception as exc:
                errors[idx] = exc

        t0 = threading.Thread(target=_worker, args=(0, fn0))
        t1 = threading.Thread(target=_worker, args=(1, fn1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert not t0.is_alive() and not t1.is_alive(), "EP collective deadlocked"
        return errors

    with (
        patch.object(FusedMoEWithLoRA, "reset_lora", autospec=True, side_effect=_fake_reset),
        patch.object(FusedMoEWithLoRA, "set_lora", autospec=True, side_effect=_fake_set),
        patch(f"{_FM}.torch.distributed.is_initialized", return_value=True),
        patch(f"{_FM}.get_ep_group", return_value=SimpleNamespace(world_size=2, cpu_group="ep_cpu", device_group=None)),
        patch(f"{_FM}.torch.distributed.all_reduce", side_effect=_two_rank_max),
    ):
        # A corrupt local set must roll back both a peer reset and a successful peer set.
        for peer_op, expected_calls in (
            (lambda: wrappers[1].reset_lora(0), 2),
            (lambda: wrappers[1].set_lora(0, "ok", []), 4),
        ):
            errs = _run_pair(lambda: wrappers[0].set_lora(0, "corrupt", []), peer_op)
            assert isinstance(errs[0], ValueError) and isinstance(errs[1], RuntimeError)
            assert collective_calls == expected_calls
            for w in wrappers:
                assert not w._lora_slots and not w._ep_lora_slots and not w._in_set_lora and w._mock_weight_slot[0] == 0

        # Subsequent valid partial-expert reload succeeds cleanly.
        errs = _run_pair(lambda: wrappers[0].set_lora(0, "ok", []), lambda: wrappers[1].reset_lora(0))
        assert errs == [None, None] and collective_calls == 6
        assert wrappers[0]._lora_slots == {0} and not wrappers[1]._lora_slots
        assert wrappers[0]._ep_lora_slots == wrappers[1]._ep_lora_slots == {0}
        assert wrappers[0]._mock_weight_slot[0] == 1 and wrappers[1]._mock_weight_slot[0] == 0
