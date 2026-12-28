# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dflash.aclgraph as aclgraph_module
import vllm_ascend.worker.v2.spec_decode.dflash.speculator as dflash_module
import vllm_ascend.worker.v2.spec_decode.dspark.speculator as speculator_module
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAMetadataBuilder, MLAParamProvider
from vllm_ascend.attention.utils import DeferredDraftSeqLens
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkSWACache
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


class _BackendA:
    @staticmethod
    def get_impl_cls():
        return object


def test_flash_attn_graph_replay_uses_device_metadata_without_host_updates(monkeypatch):
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(
        use_flashmla=False,
        use_a3_mla_sink=False,
        attn_backends={"draft.0": AscendFlashAttentionBackend},
    )
    replay = MagicMock(return_value=object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=24, num_reqs=3)
    manager.graphs = {desc: SimpleNamespace(tasks=[])}

    assert manager.run_fullgraph(desc) is replay.return_value
    replay.assert_called_once_with(desc)


def _speculator(**attributes):
    speculator = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    speculator.attn_architecture = None
    speculator.attn_backends = {name: AscendAttentionBackend for name in ("draft.0", "draft.2")}
    for name, value in attributes.items():
        setattr(speculator, name, value)
    return speculator


@pytest.mark.parametrize("expected_kernel_block_sizes", [[128], [64, 128]])
def test_set_attn_preserves_cache_group_order(monkeypatch, expected_kernel_block_sizes):
    draft_config = object()
    active_context = []

    @contextmanager
    def config_context(config):
        assert config is draft_config
        active_context.append(config)
        try:
            yield
        finally:
            active_context.pop()

    def parent_set_attn(self, _model_state, _cache, _block_tables, _input_buffers, _groups, *, kernel_block_sizes):
        assert active_context == [draft_config]
        assert kernel_block_sizes is expected_kernel_block_sizes
        self._context_slot_mappings = torch.zeros(2, dtype=torch.int64)
        self.attn_groups = [[SimpleNamespace(backend=_BackendA)]]

    def get_layers(config, layer_type, names):
        assert active_context == [draft_config]
        return {name: SimpleNamespace(get_attn_backend=lambda: _BackendA) for name in names}

    monkeypatch.setattr(speculator_module, "set_current_vllm_config", config_context)
    monkeypatch.setattr(speculator_module.DSparkSpeculator, "set_attn", parent_set_attn)
    monkeypatch.setattr(speculator_module, "get_layers_from_vllm_config", get_layers)
    monkeypatch.setattr(speculator_module, "install_ascend_dflash_input_preparation", MagicMock())
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: draft_config))
    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=128))
    speculator = _speculator(
        vllm_config=vllm_config, draft_attn_layer_names={"draft.2", "draft.0"}, context_kv_only=False
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["draft.2", "target.0", "draft.0"])])

    speculator.set_attn(None, cache, None, None, None, kernel_block_sizes=expected_kernel_block_sizes)

    assert list(speculator.attn_backends) == ["draft.2", "draft.0"]
    assert speculator._context_slot_mappings.dtype == torch.int32
    assert active_context == []


@pytest.mark.parametrize("architecture", ["Glm5DSparkForCausalLM", "DSparkDraftModel", "Qwen3DSparkModel"])
def test_deferred_lengths_require_glm_fia_only(architecture):
    target = SimpleNamespace(model_type="glm_moe_dsa")
    spec = SimpleNamespace(
        attn_architecture="MLA",
        attn_backends={"a": AscendMLABackend},
        use_dcp=False,
        use_flashmla=False,
        use_a3_mla_sink=False,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture])),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
            model_config=SimpleNamespace(hf_text_config=target),
        ),
    )
    eligible = AscendDSparkSpeculator._can_defer_draft_lens
    assert eligible(spec)
    spec.vllm_config.parallel_config.prefill_context_parallel_size = 2
    assert not eligible(spec)
    spec.vllm_config.parallel_config.prefill_context_parallel_size = 1
    for field in ("use_dcp", "use_flashmla", "use_a3_mla_sink"):
        original = getattr(spec, field)
        setattr(spec, field, True)
        assert not eligible(spec)
        setattr(spec, field, original)
    spec.attn_backends["b"] = AscendAttentionBackend
    assert not eligible(spec)
    del spec.attn_backends["b"]
    target.model_type = "qwen3"
    assert eligible(spec) == (architecture == "Glm5DSparkForCausalLM")


@pytest.mark.parametrize("full", [False, True])
def test_draft_mla_waits_once_at_first_fia_consumer(monkeypatch, full):
    events = [MagicMock(), MagicMock()]
    zeros = torch.zeros

    def cpu_zeros(*args, **kwargs):
        assert kwargs.pop("pin_memory")
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock(side_effect=events)), raising=False)
    monkeypatch.setattr(torch, "zeros", cpu_zeros)
    lengths = torch.tensor([2047, 2049, 9999], dtype=torch.int32)
    pending = DeferredDraftSeqLens(lengths, 2, 3)
    lengths[0] = 2056
    other = DeferredDraftSeqLens(lengths, 1, 3)
    events[0].record.assert_called_once_with()

    builder = AscendMLAMetadataBuilder.__new__(AscendMLAMetadataBuilder)
    builder.num_decodes = builder.num_decode_tokens = builder.num_actual_tokens = 3
    builder.graph_pad_size = -1
    builder.seq_lens = pending.host
    builder.block_table = torch.ones((3, 1), dtype=torch.int32)
    builder.use_mla_rope = False
    builder.nope_zero_rope_cache = None
    builder.attn_mask_builder = MagicMock()
    common = SimpleNamespace(
        num_reqs=3, query_start_loc_cpu=torch.arange(4), positions=torch.arange(3), deferred_draft_lens=pending
    )
    first = builder.build_decode_metadata(0, common)
    second = builder.build_decode_metadata(0, common)
    events[0].synchronize.assert_not_called()
    assert first.seq_lens_list == []
    if full:
        provider = MLAParamProvider("draft", is_draft_model=True)
        params = provider.resolve({"draft": SimpleNamespace(decode=first)})
        assert params["actual_seq_kvlen"] == [2047, 2049, 0]
    else:
        first.resolve_draft_lens()
    second.resolve_draft_lens()
    assert first.seq_lens_list == second.seq_lens_list == [2047, 2049, 0]
    assert first.max_seq_lens == 2049
    events[0].synchronize.assert_called_once_with()
    events[1].synchronize.assert_not_called()
    assert other.resolve() == [2056, 0, 0]


@pytest.mark.parametrize("architecture,defer", [("GQA", False), ("MLA", False), ("MLA", True)])
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
def test_draft_metadata_matches_full_or_actual_query_shape(monkeypatch, architecture, defer, graph_mode):
    deferred_copy = MagicMock()
    monkeypatch.setattr(speculator_module, "DeferredDraftSeqLens", deferred_copy)
    row_count = 5 if graph_mode == CUDAGraphMode.FULL else 4
    metadata = SimpleNamespace(
        actual_seq_lengths_q=[8, 16, 24, 24, 32][:row_count],
        seq_lens_list=[10, 20, 30, 0, 0][:row_count],
        seq_lens=torch.tensor([10, 20, 30, 0, 0][:row_count], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([10, 20, 30, 0, 0][:row_count], dtype=torch.int32),
        block_tables=torch.arange(row_count * 2, dtype=torch.int32).reshape(row_count, 2),
        block_table=torch.arange(row_count * 2, dtype=torch.int32).reshape(row_count, 2),
    )
    layer_metadata = SimpleNamespace(decode=metadata) if architecture == "MLA" else metadata
    parent_build = MagicMock(return_value={"draft.0": layer_metadata})
    metadata_factory = MagicMock(return_value=nullcontext())
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent_build)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(speculator_module, "build_attn_metadata_factory", metadata_factory)
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))

    speculator = _speculator(
        attn_architecture=architecture,
        _defer_draft_lens=defer,
        attn_backends={"draft.0": AscendMLABackend if architecture == "MLA" else AscendAttentionBackend},
        num_query_per_req=8,
        arange_np=np.arange(5, dtype=np.int32),
        input_buffers=SimpleNamespace(positions=object(), seq_lens=object()),
        vllm_config=SimpleNamespace(parallel_config=object()),
    )
    speculator._prepare_draft_dcp_metadata_inputs = MagicMock(return_value=None)
    batch_desc = BatchExecutionDescriptor(cg_mode=graph_mode, num_tokens=32, num_reqs=4)

    result = speculator._build_uniform_attn_metadata(
        batch_desc=batch_desc,
        num_reqs=3,
        num_query_per_req=8,
        seq_lens_cpu_upper_bound=torch.tensor([8, 8, 8]),
        step=8,
    )

    if defer:
        deferred_copy.assert_called_once_with(speculator.input_buffers.seq_lens, 3, 4)
        speculator._prepare_draft_dcp_metadata_inputs.assert_not_called()
        assert metadata_factory.call_args.kwargs["deferred_draft_lens"] is deferred_copy.return_value
    else:
        deferred_copy.assert_not_called()
        speculator._prepare_draft_dcp_metadata_inputs.assert_called_once_with(3, 4)
    assert result == {"draft.0": layer_metadata}
    assert parent_build.call_args.kwargs["batch_desc"] is batch_desc
    np.testing.assert_array_equal(parent_build.call_args.kwargs["query_start_loc_np"], [0, 8, 16, 24])
    assert metadata_factory.call_args.args[1] == (32 if graph_mode == CUDAGraphMode.FULL else 24)
    assert metadata.actual_seq_lengths_q == ([8, 16, 24, 32] if graph_mode == CUDAGraphMode.FULL else [8, 16, 24, 24])
    expected_rows = row_count if architecture == "MLA" else 4
    assert metadata.seq_lens_list == [10, 20, 30, 0, 0][:expected_rows]
    torch.testing.assert_close(metadata.seq_lens, torch.tensor(metadata.seq_lens_list, dtype=torch.int32))
    table = metadata.block_table if architecture == "MLA" else metadata.block_tables
    torch.testing.assert_close(table, torch.arange(expected_rows * 2, dtype=torch.int32).reshape(expected_rows, 2))


@pytest.mark.parametrize("mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
def test_sparse_draft_uses_decode_flags_for_mixed_target(monkeypatch, mode):
    from vllm_ascend.worker.v2 import attn_utils

    target_flags = torch.tensor([True, False, False])
    draft_flags = torch.zeros(4, dtype=torch.bool)
    positions = torch.arange(64)
    metadata = {"draft.0": object()}
    build = MagicMock(return_value=metadata)
    monkeypatch.setattr(attn_utils, "build_attn_metadata", build)
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))

    def parent_build(self, **kwargs):
        assert kwargs["batch_desc"] is desc
        return attn_utils._BUILD_ATTN_METADATA_MODULE.build_attn_metadata(is_prefilling=draft_flags)

    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent_build)
    speculator = _speculator(
        attn_architecture=None,
        use_dcp=False,
        arange_np=np.arange(5, dtype=np.int32),
        input_buffers=SimpleNamespace(positions=positions),
        vllm_config=SimpleNamespace(parallel_config=object()),
    )
    desc = BatchExecutionDescriptor(cg_mode=mode, num_tokens=32, num_reqs=4)
    with (
        attn_utils.build_attn_metadata_wrapper(),
        attn_utils.build_attn_metadata_factory(positions, 64, target_flags),
    ):
        result = speculator._build_uniform_attn_metadata(
            batch_desc=desc,
            num_reqs=3,
            num_query_per_req=8,
            seq_lens_cpu_upper_bound=torch.tensor([8, 8, 8]),
            step=8,
        )

    assert result is metadata
    build.assert_called_once()
    assert build.call_args.kwargs["is_prefilling"] is draft_flags
    assert not draft_flags.any()
    torch.testing.assert_close(
        build.call_args.kwargs["positions"], positions[: 32 if mode == CUDAGraphMode.FULL else 24]
    )
    assert target_flags.tolist() == [True, False, False]


@pytest.mark.parametrize("query_count,num_reqs_padded", [(1, 1), (7, 4)])
def test_update_draft_metadata_refreshes_all_padded_query_lengths(query_count, num_reqs_padded):
    speculator = _speculator(num_query_per_req=query_count)
    metadata = {
        name: SimpleNamespace(
            actual_seq_lengths_q=[query_count],
            seq_lens_list=list(range(num_reqs_padded)),
            seq_lens=torch.arange(num_reqs_padded, dtype=torch.int32),
            seq_lens_cpu=torch.arange(num_reqs_padded, dtype=torch.int32),
            block_tables=None,
        )
        for name in ("draft.2", "draft.0")
    }
    original_lengths = {name: value.seq_lens.clone() for name, value in metadata.items()}

    speculator._update_draft_attn_metadata(metadata, num_reqs_padded)
    for name, value in metadata.items():
        assert value.actual_seq_lengths_q == [query_count * (i + 1) for i in range(num_reqs_padded)]
        torch.testing.assert_close(value.seq_lens, original_lengths[name])
        torch.testing.assert_close(value.seq_lens_cpu, original_lengths[name])
        assert value.seq_lens_list == original_lengths[name].tolist()
        assert value.block_tables is None


@pytest.mark.parametrize("mixed", [False, True])
def test_v41_full_replay_builds_draft_metadata_once(monkeypatch, mixed):
    cache = DeepseekV41DSparkSWACache.__new__(DeepseekV41DSparkSWACache)
    cache.spec = SimpleNamespace(cache_dtype_str="bfloat16")
    backends = {"draft.0": cache.get_attn_backend()}
    if mixed:
        backends["draft.1"] = AscendAttentionBackend
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    spec = manager.speculator = _speculator(
        attn_backends=backends,
        query_cudagraph_manager=manager,
        input_buffers=SimpleNamespace(positions=torch.arange(32)),
        arange_np=np.arange(5, dtype=np.int32),
        use_dcp=False,
        vllm_config=SimpleNamespace(parallel_config=object()),
    )
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    build = MagicMock(return_value={name: object() for name in backends})
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", build)
    replay = MagicMock(return_value=object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=32, num_reqs=4)
    manager.graphs = {desc: SimpleNamespace(tasks=[])}
    lengths = torch.tensor([20, 30, 40])
    assert spec._build_uniform_attn_metadata(desc, 3, 8, lengths, step=8, causal=False) is build.return_value
    # Only the pure V4.1 case establishes that no FIA update is needed.
    if not mixed:
        assert manager.run_fullgraph(desc) is replay.return_value
        replay.assert_called_once_with(desc)
    build.assert_called_once()
    args = build.call_args.kwargs
    assert args["batch_desc"] is desc and args["num_reqs"] == 3
    assert args["seq_lens_cpu_upper_bound"] is lengths
    assert not args["causal"]
    np.testing.assert_array_equal(args["query_start_loc_np"], [0, 8, 16, 24])


@pytest.mark.parametrize("module", [speculator_module, dflash_module], ids=["dspark", "dflash"])
@pytest.mark.parametrize("enforce_eager", [False, True])
def test_draft_graph_manager_binds_speculator_and_update_stream(monkeypatch, module, enforce_eager):
    cls = module.AscendDSparkSpeculator if module is speculator_module else module.AscendDFlashSpeculator
    parent = DSparkSpeculator if module is speculator_module else dflash_module.DFlashSpeculator
    speculator = cls.__new__(cls)
    speculator.speculative_config = SimpleNamespace(enforce_eager=enforce_eager)
    speculator.update_stream = object()
    modes = []

    def init_manager(self, mode):
        modes.append(mode)
        self.query_cudagraph_manager = SimpleNamespace()

    monkeypatch.setattr(parent, "init_cudagraph_manager", init_manager)
    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)

    assert modes == [CUDAGraphMode.NONE if enforce_eager else CUDAGraphMode.FULL_DECODE_ONLY]
    assert speculator.query_cudagraph_manager.speculator is speculator
    assert speculator.query_cudagraph_manager.update_stream is speculator.update_stream


@pytest.mark.parametrize(
    "backends,flashmla,a3_sink",
    [
        ((AscendAttentionBackend,), False, False),
        ((AscendMLABackend,), False, False),
        ((AscendMLABackend,), True, False),
        ((AscendMLABackend,), False, True),
        # External MLA flags do not rule out a GQA layer with FIA updates.
        ((AscendMLABackend, AscendAttentionBackend), True, False),
        ((AscendMLABackend, AscendAttentionBackend), False, True),
    ],
)
def test_dflash_updatable_replay_resolves_current_metadata_before_replay(monkeypatch, backends, flashmla, a3_sink):
    events = []
    result, stream = object(), object()
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=14, num_reqs=2)
    graph = MagicMock(spec=UpdatableGraph)
    graph.tasks = [object()]
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(
        use_flashmla=flashmla,
        use_a3_mla_sink=a3_sink,
        attn_backends={f"draft.{i}": backend for i, backend in enumerate(backends)},
    )
    manager.graphs = {desc: graph}
    manager.update_stream = SimpleNamespace(wait_stream=lambda current: events.append(("wait", current)))
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    context_source = MagicMock(side_effect=lambda metadata: metadata)
    monkeypatch.setattr(aclgraph_module, "ContextSource", context_source)

    def replay(self, batch_desc):
        assert batch_desc is desc
        events.append(("replay", desc))
        return result

    def resolve_tasks(source):
        events.append(("resolve", source))
        return tasks

    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    graph.resolve_tasks.side_effect = resolve_tasks
    graph.update.side_effect = lambda update_stream, resolved: events.append(("update", resolved))
    for _ in range(2):
        metadata, tasks = object(), object()
        manager.speculator.draft_graph_replay_metadata = metadata
        events.clear()
        assert manager.run_fullgraph(desc) is result
        assert events == [("resolve", metadata), ("wait", stream), ("replay", desc), ("update", tasks)]
        context_source.assert_called_with(metadata)
        graph.update.assert_called_with(manager.update_stream, tasks)


def test_fia_replay_requires_built_metadata(monkeypatch):
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(
        use_flashmla=False,
        use_a3_mla_sink=False,
        attn_backends={"draft.0": AscendAttentionBackend},
        draft_graph_replay_metadata=None,
    )
    replay = MagicMock()
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=7, num_reqs=1)
    manager.graphs = {desc: SimpleNamespace(tasks=[object()])}
    with pytest.raises(AssertionError, match="requires attention metadata"):
        manager.run_fullgraph(desc)
    replay.assert_not_called()
