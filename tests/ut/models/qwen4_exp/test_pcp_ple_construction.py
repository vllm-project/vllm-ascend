# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CompilationMode, CUDAGraphMode

from vllm_ascend.attention import gdn
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp import model
from vllm_ascend.ops import head_parallel


@pytest.mark.parametrize("device_type", list(AscendDeviceType))
@pytest.mark.parametrize(
    ("tp", "pcp", "hc_sp", "moe_sp", "has_gdn", "local_gdn", "build_group"),
    [
        (2, 2, True, False, True, True, True),
        (2, 2, True, False, True, False, True),
        (2, 2, False, True, True, False, True),
        (2, 2, False, False, True, True, False),
        (2, 2, True, False, False, False, False),
        (2, 1, True, False, True, True, False),
        (1, 2, True, False, True, True, False),
    ],
)
def test_head_parallel_group_uses_global_model_config(
    tp, pcp, hc_sp, moe_sp, has_gdn, local_gdn, build_group, device_type, monkeypatch
):
    build_group = build_group and device_type in (AscendDeviceType.A2, AscendDeviceType.A3)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1,
            enable_hc_sp=hc_sp,
            use_sequence_parallel_moe=moe_sp,
            use_ubatching=False,
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=CUDAGraphMode.PIECEWISE),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                layer_types=["linear_attention" if has_gdn else "full_attention", "full_attention"],
                linear_num_key_heads=16,
                linear_num_value_heads=24,
            ),
        ),
    )
    stage_layer = SimpleNamespace(linear_attn=SimpleNamespace()) if local_gdn else SimpleNamespace()
    group = SimpleNamespace(world_size=tp * pcp)
    create_group = Mock(return_value=group)
    shard_layer = Mock()

    def init_layers(self, **kwargs):
        torch.nn.Module.__init__(self)
        assert create_group.call_count == int(build_group)
        self.layers = [stage_layer]
        self.start_layer, self.end_layer = 0, 1

    monkeypatch.setattr(model, "get_ascend_device_type", lambda: device_type)
    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: SimpleNamespace(world_size=tp))
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: SimpleNamespace(world_size=pcp))
    monkeypatch.setattr(head_parallel, "get_world_group", lambda: SimpleNamespace(local_rank=0, backend="hccl"))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: tp * pcp * 2)
    monkeypatch.setattr(head_parallel, "init_model_parallel_group", create_group)
    monkeypatch.setattr(gdn, "shard_gdn_heads_over_pcp", shard_layer)
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_layers)

    backbone = model.AscendQwen4ExpModel(vllm_config=config)
    expected_group = group if build_group else None
    assert backbone._head_parallel_group is expected_group
    if local_gdn:
        assert stage_layer.linear_attn.use_contiguous_conv_indices is True
        assert stage_layer.linear_attn.use_packed_gdn is True
    if build_group:
        create_group.assert_called_once_with([[0, 1, 2, 3], [4, 5, 6, 7]], 0, "hccl", group_name="head_parallel")
    if pcp > 1 and local_gdn:
        shard_layer.assert_called_once_with(
            stage_layer.linear_attn, config.parallel_config, head_parallel_group=expected_group
        )
    else:
        shard_layer.assert_not_called()


@pytest.mark.parametrize(
    ("dp", "pcp", "expected"),
    [(1, 1, ["base"]), (4, 1, ["base"]), (1, 2, ["PCP"]), (2, 2, ["PCP"]), (4, 2, ["PCP"]), (1, 4, ["PCP"])],
)
def test_ple_construction_and_registration(monkeypatch, dp, pcp, expected):
    calls = []
    registry: dict[str, object] = {}
    text = SimpleNamespace(linear_num_key_heads=16, linear_num_value_heads=24)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        parallel_config=SimpleNamespace(
            use_ubatching=False,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(static_forward_context=registry),
    )
    prefix = "model.layers.2.ple"

    class RecordingPLE:
        def __init__(self, cfg, vllm_config, *, prefix, layer_idx, ple_dense_layer_id, use_sequence_parallel):
            assert cfg is text and vllm_config is config
            assert (layer_idx, ple_dense_layer_id, use_sequence_parallel) == (2, 1, False)
            assert prefix not in registry
            self.prefix = prefix
            self.ple_dense_layer_id = ple_dense_layer_id
            registry[prefix] = self
            calls.append("base" if type(self) is RecordingPLE else "PCP")

    class RecordingPCPPLE(RecordingPLE):
        pass

    def init_decoder(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        self.config = text
        ple = model.upstream_model.Qwen4ExpPLELayer(
            text, vllm_config=vllm_config, prefix=prefix, layer_idx=2, ple_dense_layer_id=1, use_sequence_parallel=False
        )
        self.layers = [SimpleNamespace(ple=ple, layer_idx=2, use_hc_sequence_parallel=False), SimpleNamespace(ple=None)]
        self.start_layer, self.end_layer = 0, len(self.layers)

    monkeypatch.setattr(model, "Qwen4ExpPLELayer", RecordingPLE)
    monkeypatch.setattr(model, "AscendPCPPLELayer", RecordingPCPPLE)
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_decoder)
    backbone = model.AscendQwen4ExpModel(vllm_config=config, prefix=prefix)
    assert calls == expected
    assert registry[prefix] is backbone.layers[0].ple
    assert backbone.layers[1].ple is None


def _gdn_config(tp, pcp, dcp):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            enable_hc_sp=True,
            use_sequence_parallel_moe=True,
            use_ubatching=False,
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                layer_types=["linear_attention", "indexed_attention"],
                linear_num_key_heads=16,
                linear_num_value_heads=32,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("tp", "moe_sp", "mode", "graph"),
    [
        (3, True, CompilationMode.NONE, CUDAGraphMode.NONE),
        (2, False, CompilationMode.NONE, CUDAGraphMode.NONE),
        (2, True, CompilationMode.VLLM_COMPILE, CUDAGraphMode.NONE),
        (2, True, CompilationMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY),
    ],
)
def test_gdn_preserves_decoder_sp_for_unsupported_config(tp, moe_sp, mode, graph):
    config = _gdn_config(tp, 2, 1)
    config.parallel_config.use_sequence_parallel_moe = moe_sp
    config.compilation_config.mode = mode
    config.compilation_config.cudagraph_mode = graph
    assert not model._can_gather_gdn_shards_in_order(config)


@pytest.mark.parametrize("local_gdn", [False, True])
@pytest.mark.parametrize(
    ("tp", "pcp", "dcp", "order"),
    [
        (2, 2, 1, [0, 2, 3, 1]),
        (2, 4, 4, [0, 2, 4, 6, 7, 5, 3, 1]),
        (2, 8, 1, [0, 2, 4, 6, 8, 10, 12, 14, 15, 13, 11, 9, 7, 5, 3, 1]),
        (4, 2, 1, [0, 1, 4, 5, 6, 7, 2, 3]),
        (4, 4, 4, [0, 1, 4, 5, 8, 9, 12, 13, 14, 15, 10, 11, 6, 7, 2, 3]),
        (8, 2, 2, [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7]),
    ],
)
def test_gdn_ordered_gather_owns_sp_only_for_gdn(monkeypatch, local_gdn, tp, pcp, dcp, order):
    config = _gdn_config(tp, pcp, dcp)
    size = tp * pcp
    physical = [list(range(size)), list(range(size, 2 * size))]
    expected = [[ranks[i] for i in order] for ranks in physical]
    head = SimpleNamespace(group_ranks=physical, ranks=physical[1])
    ordered = SimpleNamespace(device_group=object(), ranks=expected[1])
    qsa = SimpleNamespace(use_hc_sequence_parallel=True)
    recurrent = SimpleNamespace(linear_attn=SimpleNamespace(), use_hc_sequence_parallel=True)
    create = Mock(return_value=ordered)

    def init_layers(self, **kwargs):
        torch.nn.Module.__init__(self)
        create.assert_called_once_with(expected, 0, "hccl", group_name="gdn_input")
        self.layers = [recurrent, qsa] if local_gdn else [qsa]
        self.start_layer, self.end_layer = 0, len(self.layers)

    monkeypatch.setattr(model, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.setattr(head_parallel, "create_head_parallel_group", lambda: head)
    monkeypatch.setattr(head_parallel, "get_world_group", lambda: SimpleNamespace(local_rank=0, backend="hccl"))
    monkeypatch.setattr(head_parallel, "init_model_parallel_group", create)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda pg: ordered.ranks)
    monkeypatch.setattr(gdn, "shard_gdn_heads_over_pcp", Mock())
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_layers)
    backbone = model.AscendQwen4ExpModel(vllm_config=config)
    assert backbone._head_parallel_group is head
    assert backbone._gdn_input_group is ordered
    assert qsa.use_hc_sequence_parallel
    if local_gdn:
        assert not recurrent.use_hc_sequence_parallel
        assert recurrent.linear_attn.gdn_input_group is ordered


@pytest.mark.parametrize("coordinator_sorted", [False, True])
def test_gdn_input_rejects_sorted_group(monkeypatch, coordinator_sorted):
    head = SimpleNamespace(group_ranks=[list(range(4))], ranks=list(range(4)))
    ordered = SimpleNamespace(device_group=object(), ranks=list(range(4)) if coordinator_sorted else [0, 2, 3, 1])
    monkeypatch.setattr(head_parallel, "get_world_group", lambda: SimpleNamespace(local_rank=0, backend="hccl"))
    monkeypatch.setattr(head_parallel, "init_model_parallel_group", Mock(return_value=ordered))
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda pg: list(range(4)))
    with pytest.raises(RuntimeError, match="PCP chunk order"):
        head_parallel.create_gdn_input_group(head, tp_size=2)


@pytest.mark.parametrize(("ordered", "local_rows"), [(True, 4), (False, 4), (False, 3)])
def test_gdn_sp_input_preserves_output_shard(monkeypatch, ordered, local_rows):
    local = torch.tensor([[0.0], [1.0]])
    full = torch.arange(2 * local_rows, dtype=torch.float32).view(-1, 1)
    metadata = SimpleNamespace(
        pcp_local_idx=torch.arange(local_rows),
        pcp_scatter_idx=torch.tensor([0, 1, 6, 7, 2, 3, 4, 5]),
        pcp_scatter_mask=torch.ones(8, dtype=torch.bool),
        pcp_ordered_gather=ordered,
    )
    projection = Mock(return_value=(local, None))
    projection.pcp_group.world_size = projection.tp_group.world_size = 2
    projection.reduce_results = False
    projection.can_reduce_scatter_rows.return_value = True
    gather = Mock(return_value=full)
    layer = SimpleNamespace(
        prefix="gdn",
        out_proj=projection,
        gdn_input_group=SimpleNamespace(all_gather=gather),
        num_v_heads=4,
        tp_size=4,
        head_v_dim=1,
        gqa_interleaved_layout=False,
        use_packed_gdn=True,
        in_proj_qkvz=Mock(return_value=(full, None)),
        in_proj_ba=Mock(return_value=(full, None)),
    )
    monkeypatch.setattr(gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"gdn": metadata}))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    tp_rows = torch.tensor([[0.0], [1.0], [6.0], [7.0]])
    sp_gather = Mock(return_value=tp_rows)
    pcp_gather = Mock(return_value=full)
    tp_reduce = Mock(return_value=local)
    monkeypatch.setattr(gdn, "sp_all_gather", sp_gather)
    monkeypatch.setattr(gdn, "sp_reduce_scatter", tp_reduce)
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", pcp_gather)
    monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", Mock(return_value=tp_rows[:local_rows]))
    norm_scatter = Mock()
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", norm_scatter)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", Mock())

    assert gdn.AscendGatedDeltaNetAttention.forward(layer, local) is local
    if ordered:
        gather.assert_called_once_with(local, dim=0)
        sp_gather.assert_not_called()
        pcp_gather.assert_not_called()
    else:
        gather.assert_not_called()
        sp_gather.assert_called_once_with(local)
        torch.testing.assert_close(pcp_gather.call_args.args[0], tp_rows[:local_rows])
    layer.in_proj_qkvz.assert_called_once_with(full)
    layer.in_proj_ba.assert_called_once_with(full)
    if local_rows == 4:
        assert norm_scatter.call_args.args[4] is metadata.pcp_scatter_idx
        assert projection.call_args.kwargs == {"input_is_scatter_ordered": True}
        tp_reduce.assert_not_called()
    else:
        norm_scatter.assert_not_called()
        tp_reduce.assert_called_once()
