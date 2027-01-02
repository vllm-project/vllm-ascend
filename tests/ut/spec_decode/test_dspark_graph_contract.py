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
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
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


@pytest.mark.parametrize("architecture", ["GQA", "MLA"])
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.FULL, CUDAGraphMode.NONE])
def test_draft_metadata_matches_full_or_actual_query_shape(monkeypatch, architecture, graph_mode):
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
        attn_backends={"draft.0": AscendMLABackend if architecture == "MLA" else AscendAttentionBackend},
        num_query_per_req=8,
        arange_np=np.arange(5, dtype=np.int32),
        input_buffers=SimpleNamespace(positions=object()),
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


@pytest.mark.parametrize("updates", [True, False])
def test_draft_graph_replays_in_place_via_speculator_device_update_flag(monkeypatch, updates):
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    metadata = {"draft.0": object()}
    manager.speculator = SimpleNamespace(
        attn_backends={"draft.0": AscendAttentionBackend},
        supports_decode_metadata_update=updates,
        draft_graph_replay_metadata=None if updates else metadata,
    )
    replay = MagicMock(return_value=object())
    update = MagicMock(return_value=object())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", replay)
    monkeypatch.setattr(manager, "_updatable_graph_replay", update)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=5, num_reqs=1)
    manager.graphs = {desc: SimpleNamespace(tasks=[object()])}
    if updates:
        assert manager.run_fullgraph(desc) is replay.return_value
        update.assert_not_called()
    else:
        assert manager.run_fullgraph(desc) is update.return_value
        update.assert_called_once_with(desc, metadata)


@pytest.mark.parametrize(
    ("use_dcp", "pcp_size", "pcp_manager", "mixed_unsupported", "expected_enabled", "expected_updates"),
    [
        (False, 1, None, False, True, True),
        (True, 1, None, False, False, False),
        (False, 2, None, False, False, False),
        (False, 1, object(), False, False, False),
        (False, 1, None, True, True, False),
    ],
)
def test_set_attn_uses_opt_in_draft_metadata_hook_and_all_group_check(
    monkeypatch, use_dcp, pcp_size, pcp_manager, mixed_unsupported, expected_enabled, expected_updates
):
    class _BackendNamed:
        @staticmethod
        def get_name():
            return "CUSTOM_DRAFT_BACKEND"

    class _OptInBuilder:
        def __init__(self):
            self.calls: list[dict[str, object]] = []
            self.supports_draft_decode_metadata_update = False

        def configure_draft_decode_metadata_update(
            self, *, causal: bool, query_width: int | None, enabled: bool, positions: torch.Tensor
        ):
            self.positions = positions
            self.calls.append({"causal": causal, "query_width": query_width, "enabled": enabled})
            self.supports_draft_decode_metadata_update = enabled and not causal

    class _FakeGroup:
        def __init__(self, backend, builder):
            self.backend = backend
            self.metadata_builders = [] if builder is None else [builder]

        def get_metadata_builder(self, ubatch_id: int = 0):
            return self.metadata_builders[ubatch_id]

        @property
        def supports_draft_decode_metadata_update(self) -> bool:
            return not self.metadata_builders or bool(self.get_metadata_builder().supports_draft_decode_metadata_update)

    opt_in_builder = _OptInBuilder()
    groups = [[_FakeGroup(_BackendNamed, opt_in_builder), _FakeGroup(_BackendNamed, None)]]
    if mixed_unsupported:
        unsupported_builder = SimpleNamespace(supports_draft_decode_metadata_update=False)
        groups.append([_FakeGroup(_BackendNamed, unsupported_builder)])

    draft_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size))

    def parent_set_attn(self, _model_state, _cache, _block_tables, _input_buffers, _groups, **_kwargs):
        self._context_slot_mappings = torch.zeros(2, dtype=torch.int64)
        self.attn_groups = groups
        self.supports_decode_metadata_update = False

    monkeypatch.setattr(speculator_module, "set_current_vllm_config", lambda _cfg: nullcontext())
    monkeypatch.setattr(speculator_module.DSparkSpeculator, "set_attn", parent_set_attn)
    monkeypatch.setattr(
        speculator_module,
        "get_layers_from_vllm_config",
        lambda _cfg, _cls, names: {name: SimpleNamespace(get_attn_backend=lambda: _BackendNamed) for name in names},
    )
    monkeypatch.setattr(
        speculator_module,
        "detect_draft_attn_architecture",
        lambda *_args, **_kwargs: ("OTHER", False, False),
    )
    monkeypatch.setattr(speculator_module, "install_ascend_dflash_input_preparation", lambda: None)
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: draft_config))

    speculator = _speculator(
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(block_size=128)),
        draft_attn_layer_names={"draft.0"},
        _group_causal={0: False, 1: True},
        num_query_per_req=6,
        input_buffers=SimpleNamespace(positions=torch.arange(12)),
        use_dcp=use_dcp,
        pcp_manager=pcp_manager,
        context_kv_only=True,
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["draft.0"])])
    speculator.set_attn(None, cache, None, None, None, kernel_block_sizes=[128])

    assert opt_in_builder.calls == [{"causal": False, "query_width": 6, "enabled": expected_enabled}]
    assert opt_in_builder.positions is speculator.input_buffers.positions
    assert speculator.supports_decode_metadata_update is expected_updates


def _make_v41_builder(
    *,
    cache_kind: str = "swa",
    device_type: str = "npu",
    uses_a5: bool = False,
    pcp: int = 1,
    dcp: int = 1,
    num_kv_heads: int = 1,
    window_size: int = 128,
    max_tokens: int = 64,
):
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41SWAMetadataBuilder

    builder = AscendDSAV41SWAMetadataBuilder.__new__(AscendDSAV41SWAMetadataBuilder)
    builder._cache_kind = cache_kind
    builder.device = SimpleNamespace(type=device_type)
    builder._uses_a5_packed_cache = uses_a5
    builder._build_query_metadata = True
    builder._window_size = window_size
    builder._max_tokens = max_tokens
    builder._draft_swa_query_width = None
    builder._draft_positions = None
    builder._dspark_swa_indices = None
    builder._dspark_swa_lengths = None
    builder.layer_names = ["draft.0.attn"]
    builder.kv_cache_spec = SimpleNamespace(num_kv_heads=num_kv_heads, block_size=128, num_states=128)
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            tensor_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=5),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_attention_heads=16, head_dim=512, index_topk=512)
        ),
    )
    builder.supports_draft_decode_metadata_update = False
    return builder


@pytest.mark.parametrize(
    ("kwargs", "causal", "query_width", "enabled", "expected"),
    [
        # Eligible non-causal SWA builder.
        ({}, False, 6, True, True),
        # Speculator-level PCP/DCP fallback disables the hook cleanly.
        ({}, False, 6, False, False),
        # Causal draft layer falls back.
        ({}, True, 6, True, False),
        # A5 packed cache falls back.
        ({"uses_a5": True}, False, 6, True, False),
        # PCP > 1 falls back.
        ({"pcp": 2}, False, 6, True, False),
        # DCP > 1 falls back.
        ({"dcp": 2}, False, 6, True, False),
        # Multi-KV-head falls back.
        ({"num_kv_heads": 2}, False, 6, True, False),
        # Host CPU device falls back.
        ({"device_type": "cpu"}, False, 6, True, False),
        # Non-SWA cache kind falls back.
        ({"cache_kind": "long_kv"}, False, 6, True, False),
        # int32 offset overflow (including exact 2**31 boundary) fails closed BEFORE allocation.
        ({"window_size": 128, "max_tokens": (1 << 23)}, False, 6, True, False),
        ({"window_size": 128, "max_tokens": (1 << 23) - 1}, False, 6, True, True),
    ],
)
def test_v41_configure_draft_decode_metadata_update_gating_and_overflow_fallback(
    monkeypatch, kwargs, causal, query_width, enabled, expected
):
    from vllm_ascend.attention import dsa_v41 as dsa_v41_module

    monkeypatch.setattr(dsa_v41_module, "HAS_TRITON", True)
    builder = _make_v41_builder(**kwargs)
    builder.configure_draft_decode_metadata_update(causal=causal, query_width=query_width, enabled=enabled)
    assert builder.supports_draft_decode_metadata_update is expected
    assert builder._dspark_swa_indices is None


@pytest.mark.parametrize(
    ("missing_field", "override_value"),
    [
        ("positions", None),
        ("query_start_loc", None),
        ("block_table_tensor", None),
        ("query_start_loc", torch.tensor([0, 5], dtype=torch.int32)),
        ("block_table_tensor", torch.zeros(2, dtype=torch.int32)),
        ("block_table_tensor", torch.zeros((1, 4), dtype=torch.int32)),
    ],
)
def test_v41_capture_fails_closed_on_missing_or_invalid_buffers(monkeypatch, missing_field, override_value):
    from vllm_ascend.attention import dsa_v41 as dsa_v41_module

    monkeypatch.setattr(dsa_v41_module, "HAS_TRITON", True)
    builder = _make_v41_builder(device_type="cpu")
    builder.device = torch.device("cpu")
    builder.supports_draft_decode_metadata_update = True
    built_req = SimpleNamespace(num_reqs=2, num_input_tokens=10, seq_lens=None, cache_seq_lens=None)
    builder.build = MagicMock(return_value=built_req)

    fields = {
        "num_reqs": 2,
        "positions": torch.arange(10, dtype=torch.int64),
        "seq_lens": torch.tensor([10, 12], dtype=torch.int32),
        "slot_mapping": torch.arange(10, dtype=torch.int64),
        "query_start_loc": torch.tensor([0, 5, 10], dtype=torch.int32),
        "block_table_tensor": torch.zeros((2, 4), dtype=torch.int32),
        "max_query_len": 5,
    }
    fields[missing_field] = override_value
    req = builder.build_for_cudagraph_capture(SimpleNamespace(**fields))
    assert req is built_req
    assert builder.supports_draft_decode_metadata_update is False


def test_v41_capture_fails_closed_on_device_mismatch_and_resyncs_speculator(monkeypatch):
    from vllm_ascend.attention import dsa_v41 as dsa_v41_module

    monkeypatch.setattr(dsa_v41_module, "HAS_TRITON", True)

    # Indexless builder device (e.g. torch.device("npu")) must still match concrete npu:0 capture buffers,
    # while mismatched device types (e.g. cpu tensor on npu builder) on any persistent buffer must fail closed.
    builder_npu = _make_v41_builder(device_type="npu")
    builder_npu.device = torch.device("npu")
    fake_npu0 = SimpleNamespace(device=torch.device("npu", 0))
    fake_cpu = SimpleNamespace(device=torch.device("cpu"))
    base_fields = {
        "positions": fake_npu0,
        "seq_lens": fake_npu0,
        "slot_mapping": fake_npu0,
        "query_start_loc": fake_npu0,
        "block_table_tensor": fake_npu0,
        "max_query_len": 5,
    }
    assert builder_npu._can_bind_persistent_capture_buffers(SimpleNamespace(**base_fields))
    for field in ("positions", "seq_lens", "slot_mapping", "query_start_loc", "block_table_tensor"):
        mismatched = dict(base_fields)
        mismatched[field] = fake_cpu
        assert not builder_npu._can_bind_persistent_capture_buffers(SimpleNamespace(**mismatched))
        builder_npu.supports_draft_decode_metadata_update = True
        built_req = SimpleNamespace(num_reqs=2, num_input_tokens=10)
        builder_npu.build = MagicMock(return_value=built_req)
        assert builder_npu.build_for_cudagraph_capture(SimpleNamespace(**mismatched)) is built_req
        assert builder_npu.supports_draft_decode_metadata_update is False

    # DFlashAclGraphManager.capture re-syncs speculator._configure_decode_metadata_update()
    # so subsequent FULL replays revert to host metadata rebuilds.
    reconfigured = []
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(_configure_decode_metadata_update=lambda: reconfigured.append(True))
    monkeypatch.setattr(aclgraph_module, "communicator_switch", nullcontext)
    monkeypatch.setattr(aclgraph_module, "model_capture_wrapper", lambda *args: nullcontext())
    monkeypatch.setattr(DFlashCudaGraphManager, "capture", lambda *args, **kwargs: None)
    manager.capture(
        forward_fn=lambda *a: None,
        input_buffers=object(),
        block_tables=object(),
        attn_groups=[],
        kv_cache_config=object(),
        max_model_len=128,
    )
    assert reconfigured == [True]


def test_v41_in_graph_refresh_distinct_mutations_and_padded_row_masking(monkeypatch):
    from vllm_ascend.attention import dsa_v41 as dsa_v41_module

    builder = _make_v41_builder(device_type="cpu", window_size=128, max_tokens=10)
    builder.device = torch.device("cpu")

    # Persistent input buffers rewritten before each replay (oversized beyond 2-req bucket to test slicing).
    # Request 0 is live (tokens 0..4), request 1 is padded (query_start_loc = [0, 5, 5]).
    # Padded rows 5..9 intentionally contain stale non-negative slots from an earlier replay.
    query_start_loc = torch.tensor([0, 5, 5, 5], dtype=torch.int32)
    seq_lens = torch.tensor([12, 0, 0], dtype=torch.int32)
    draft_input_slots = torch.tensor([100, 101, 102, 103, 104, 777, 778, 779, 780, 781], dtype=torch.int64)
    positions = torch.tensor([7, 8, 9, 10, 11, 0, 0, 0, 0, 0], dtype=torch.int64)
    builder.configure_draft_decode_metadata_update(causal=False, query_width=5, positions=positions)
    builder.supports_draft_decode_metadata_update = True

    slot_mapping = torch.full((10, 2), -9, dtype=torch.int32)
    flat_slot_mapping = torch.full((10,), -9, dtype=torch.int64)
    smla_metadata = torch.zeros(4, dtype=torch.int32)
    block_table = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=torch.int32)

    # Seed build() output with detached clones to verify build_for_cudagraph_capture() rebinds live views.
    req = dsa_v41_module.AscendDSAV41Metadata(
        block_table=block_table[:2].clone(),
        query_start_loc=query_start_loc[:3].clone(),
        seq_lens=seq_lens[:2].clone(),
        slot_mapping=slot_mapping,
        flat_slot_mapping=flat_slot_mapping,
        compress_ratio=1,
        storage_block_size=16,
        is_compressor_state=False,
        cache_kind="swa",
        num_actual_tokens=10,
        num_input_tokens=10,
        num_reqs=2,
        max_query_len=5,
        max_seq_len=32,
        smla_metadata=smla_metadata,
    )
    # DFlash supplies zero-filled placeholder positions to the common builder.
    common = AscendCommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        num_reqs=2,
        num_actual_tokens=10,
        num_input_tokens=10,
        max_query_len=5,
        max_seq_len=32,
        block_table_tensor=block_table,
        slot_mapping=draft_input_slots,
        positions=torch.zeros_like(positions),
        causal=False,
    )
    builder.build = MagicMock(return_value=req)
    req = builder.build_for_cudagraph_capture(common)
    assert req.query_start_loc.shape == (3,)
    assert req.query_start_loc.data_ptr() == query_start_loc.data_ptr()
    assert req.block_table.shape == (2, 4)
    assert req.block_table.data_ptr() == block_table.data_ptr()
    req.ori_sparse_indices, req.ori_topk_length = builder._dspark_query_indices(req)
    # W + Q = 128 + 5 = 133 > 128 aligns to 256 static columns.
    assert req.ori_sparse_indices.shape == (10, 1, 256)
    indices_ptr = req.ori_sparse_indices.data_ptr()
    lengths_ptr = req.ori_topk_length.data_ptr()
    slot_ptr = req.slot_mapping.data_ptr()

    def _cpu_slot_mapping(
        slots,
        pos,
        q_start,
        num_tokens,
        num_actual_reqs,
        num_actual_tokens,
        page_size,
        compress_ratio,
        *,
        coordinates_output,
        flat_output,
    ):
        assert compress_ratio == 1
        valid_end = min(int(q_start[num_actual_reqs].item()), num_actual_tokens)
        idx = torch.arange(num_tokens)
        valid = (idx < valid_end) & (slots >= 0)
        safe = slots.clamp_min(0)
        flat_output.copy_(torch.where(valid, slots, -1))
        coordinates_output[:, 0].copy_(torch.where(valid, safe // page_size, -1))
        coordinates_output[:, 1].copy_(torch.where(valid, safe % page_size, -1))
        return coordinates_output, flat_output

    rope_positions_seen = []
    smla_calls = []
    swa_block_tables_seen = []
    orig_build_dspark_swa_indices = dsa_v41_module.build_dspark_swa_indices

    def _spy_dspark_swa_indices(bt, *args, **kwargs):
        swa_block_tables_seen.append((bt.data_ptr(), bt.clone()))
        return orig_build_dspark_swa_indices(bt, *args, **kwargs)

    monkeypatch.setattr(dsa_v41_module, "build_packed_cache_slot_mapping", _cpu_slot_mapping)
    monkeypatch.setattr(dsa_v41_module, "build_dspark_swa_indices", _spy_dspark_swa_indices)
    monkeypatch.setattr(
        dsa_v41_module,
        "get_cos_and_sin_dsa",
        lambda pos, use_cache, layer_names: rope_positions_seen.append((pos.clone(), use_cache, list(layer_names))),
    )
    monkeypatch.setattr(
        builder,
        "_write_standard_smla_metadata",
        lambda r, out, max_len: smla_calls.append((r.query_start_loc.clone(), max_len)),
    )

    # Pass 1: initial refresh verifies padded rows 5..9 output -1 even with stale non-negative slots.
    builder.update_draft_decode_metadata(req)
    assert req.flat_slot_mapping is not None
    assert req.ori_sparse_indices is not None
    assert req.ori_topk_length is not None
    assert req.ori_sparse_indices.data_ptr() == indices_ptr
    assert req.ori_topk_length.data_ptr() == lengths_ptr
    assert req.slot_mapping.data_ptr() == slot_ptr
    assert torch.all(req.slot_mapping[5:] == -1)
    assert torch.all(req.flat_slot_mapping[5:] == -1)
    assert torch.all(req.ori_sparse_indices[5:] == -1)
    assert torch.all(req.ori_topk_length[5:] == 0)
    snap_slots_1 = req.slot_mapping.clone()
    snap_indices_1 = req.ori_sparse_indices.clone()

    # Pass 2: mutate ONLY positions -> RoPE sees new positions; slot_mapping & ori_sparse_indices unchanged.
    positions[:5].copy_(torch.tensor([20, 21, 22, 23, 24], dtype=torch.int64))
    builder.update_draft_decode_metadata(req)
    assert torch.equal(rope_positions_seen[-1][0][:5], torch.tensor([20, 21, 22, 23, 24]))
    assert torch.equal(req.slot_mapping, snap_slots_1)
    assert torch.equal(req.ori_sparse_indices, snap_indices_1)

    # Pass 3: mutate ONLY draft_input_slots -> slot_mapping updates in-place; ori_sparse_indices unchanged.
    draft_input_slots[:5].copy_(torch.tensor([200, 201, 202, 203, 204], dtype=torch.int64))
    builder.update_draft_decode_metadata(req)
    assert not torch.equal(req.slot_mapping[:5], snap_slots_1[:5])
    assert torch.all(req.slot_mapping[5:] == -1)
    assert torch.equal(req.ori_sparse_indices, snap_indices_1)

    # Pass 4: mutate ONLY seq_lens -> ori_sparse_indices & ori_topk_length update in-place.
    seq_lens[0] = 20
    builder.update_draft_decode_metadata(req)
    assert not torch.equal(req.ori_sparse_indices[:5], snap_indices_1[:5])
    assert torch.all(req.ori_topk_length[:5] == 20)
    assert torch.all(req.ori_sparse_indices[5:] == -1)

    # Pass 5: mutate persistent query_start_loc and block_table in-place -> all consumers see live updates.
    query_start_loc[:3].copy_(torch.tensor([0, 5, 10], dtype=torch.int32))
    seq_lens[1] = 15
    block_table[:2].copy_(torch.tensor([[41, 42, 43, 44], [51, 52, 53, 54]], dtype=torch.int32))
    builder.update_draft_decode_metadata(req)
    assert torch.all(req.slot_mapping[5:] != -1)
    assert torch.all(req.flat_slot_mapping[5:] == draft_input_slots[5:])
    assert torch.all(req.ori_topk_length[5:] == 15)
    assert swa_block_tables_seen[-1][0] == block_table.data_ptr()
    assert torch.equal(swa_block_tables_seen[-1][1], block_table[:2])
    assert torch.equal(smla_calls[-1][0], torch.tensor([0, 5, 10], dtype=torch.int32))
    assert len(smla_calls) == 5


def test_build_dspark_swa_indices_triton_forwards_non_contiguous_strides(monkeypatch):
    from vllm_ascend.ops.triton.spec_decode import dspark_swa_indices as swa_triton

    launched = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                launched.append((grid, args, kwargs))

            return _launch

    monkeypatch.setattr(swa_triton, "_build_dspark_swa_indices_kernel", _FakeKernel())
    q_base = torch.tensor([0, 99, 5, 99, 10, 99], dtype=torch.int32)
    s_base = torch.tensor([12, 99, 18, 99], dtype=torch.int32)
    q_strided = q_base[::2]
    s_strided = s_base[::2]
    assert q_strided.stride(0) == 2 and s_strided.stride(0) == 2

    idx_out = torch.empty((10, 1, 256), dtype=torch.int32)
    len_out = torch.empty((10, 1), dtype=torch.int32)
    out_idx, out_len = swa_triton.build_dspark_swa_indices_triton(
        q_strided,
        s_strided,
        num_tokens=10,
        index_width=256,
        window_size=128,
        indices_output=idx_out,
        lengths_output=len_out,
    )
    assert out_idx is idx_out
    assert out_len is len_out
    assert len(launched) == 1
    _, _, kwargs = launched[0]
    assert kwargs["Q_STRIDE"] == 2
    assert kwargs["SEQ_STRIDE"] == 2
    assert kwargs["WINDOW_SIZE"] == 128
