# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the production FlashMLA DCP orchestration.

Run with --confcutdir=tests/ut/attention without vLLM/torch_npu installed.
Only dependencies, attention kernels and collectives are emulated. Dense
attention is the independent reference; this is not NPU or ACL graph evidence.
"""

import ast
import runpy
import sys
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def load_method(path, class_name, method, scope):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), scope)
    return scope[method]


def local_lengths(lengths, *, dcp_size, dcp_rank, cp_kv_cache_interleave_size):
    # Stand-in for vLLM's public helper; expectations below enumerate owners.
    tile = cp_kv_cache_interleave_size
    base = lengths // (tile * dcp_size) * tile
    return base + (lengths % (tile * dcp_size) - dcp_rank * tile).clamp(0, tile)


def scatter_current(*, key, value, key_cache, value_cache, slot_mapping, cache_mode):
    assert cache_mode == "Norm"
    for token, slot in enumerate(slot_mapping.tolist()):
        if slot >= 0:
            key_cache[slot // 128, slot % 128].copy_(key[token])
            value_cache[slot // 128, slot % 128].copy_(value[token])


def paged_attention(query, cache, **kwargs):
    """CPU replacement for the external op, with its NTD/NT return contract."""
    heads, tokens = query.shape[1], query.shape[0]
    output = torch.zeros(heads, tokens, 512, dtype=query.dtype)
    lse = torch.full((heads, tokens), torch.inf, dtype=torch.float32)
    cu, used = kwargs["cu_seqlens_q"], kwargs["seqused_q"]
    for request, length in enumerate(kwargs["cache_seqlens"].tolist()):
        qlen = int(used[request])
        if not length or not qlen:
            continue
        indices = torch.arange(length)
        blocks = kwargs["block_table"][request, indices // 128].long()
        keys = cache[blocks, indices % 128, 0].double()
        for offset in range(qlen):
            token = int(cu[request]) + offset
            visible = length - qlen + offset + 1 if kwargs["mask_mode"] in (3, 4) else length
            start = max(0, visible - kwargs["win_left"] - 1) if kwargs["mask_mode"] == 4 else 0
            scores = query[token].double() @ keys[start:visible].T * kwargs["softmax_scale"]
            output[:, token] = (scores.softmax(-1) @ keys[start:visible, :512]).to(query.dtype)
            lse[:, token] = scores.logsumexp(-1).float()
    return output, lse


def combine_outputs(
    recv,
    head_dim,
    *,
    scatter_dim,
    return_lse=False,
    local_output=None,
    local_lse=None,
    local_output_mask=None,
    **kwargs,
):
    assert head_dim == 512 and scatter_dim == 1
    if isinstance(recv, torch.Tensor):
        assert recv.ndim == 4 and recv.shape[0] == 1 and recv.shape[-1] == head_dim + 1
        result_dtype = recv.dtype
        outputs, lses = [recv[0, ..., :head_dim]], [recv[0, ..., head_dim:]]
    else:
        outputs, lses = recv
        result_dtype = recv[0][0].dtype
    if local_output is not None:
        outputs = [*outputs, local_output]
        if local_output_mask is not None:
            local_lse = local_lse.masked_fill(local_output_mask[:, None, None], -torch.inf)
        lses = [*lses, local_lse]
    outputs = torch.stack(outputs).double()
    stats = torch.stack(lses).double()
    valid = torch.isfinite(stats)
    stats = torch.where(valid, stats, -torch.inf)
    maximum = stats.amax(0)
    maximum = torch.where(torch.isfinite(maximum), maximum, 0)
    weights = torch.exp(stats - maximum)
    normalizer = weights.sum(0)
    outputs = torch.where(valid, outputs, 0)
    result = (outputs * weights).sum(0) / normalizer.clamp_min(1e-300)
    result = result.to(result_dtype)
    if return_lse:
        merged_lse = (maximum + normalizer.log()).to(torch.float32)
        return torch.cat((result, merged_lse), dim=-1)
    return result


@pytest.fixture
def runtime(monkeypatch):
    """Bind production DCP methods to CPU attention, stream and collective emulators."""
    events: list[tuple[str, ...]] = []
    recorded_streams = []
    active_stream = ["main"]
    current_query_storages: set[int] = set()
    original_copy = torch.Tensor.copy_
    original_float = torch.Tensor.float

    def float_tensor(tensor, *args, **kwargs):
        if tensor.ndim == 3 and tensor.shape[-1] == 512:
            events.append(("history_pack", active_stream[0]))
        return original_float(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "float", float_tensor)

    def copy_tensor(destination, *args, **kwargs):
        if destination.untyped_storage().data_ptr() in current_query_storages:
            events.append(("query_copy", active_stream[0]))
        return original_copy(destination, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_tensor)

    def scatter(**kwargs):
        events.append(("scatter", active_stream[0]))
        return scatter_current(**kwargs)

    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            events.append(("record", self.name))
            return self.name

        def wait_event(self, event):
            events.append(("wait", self.name, event))

    main_stream, attn_stream = Stream("main"), Stream("attn")

    @contextmanager
    def on_stream(stream):
        previous = active_stream[0]
        active_stream[0] = stream.name
        try:
            yield
        finally:
            active_stream[0] = previous

    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(current_stream=lambda: main_stream, stream=on_stream), raising=False
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: recorded_streams.append((tensor, stream)))

    def install(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def load(name, relative):
        return install(name, **runpy.run_path(str(ROOT / relative), run_name=name))

    install("vllm_ascend")
    utils = install(
        "vllm_ascend.attention.utils",
        get_flashmla_ops=lambda: None,
        get_quant_flashmla_ops=lambda: None,
        np=np,
        torch=torch,
    )
    tree = ast.parse((ROOT / "vllm_ascend/attention/utils.py").read_text(encoding="utf-8"))
    constant = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "MLA_FLASH_SUPPORTED_Q_HEADS" for target in node.targets)
    )
    prefill_flags = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "apply_prefill_as_decode_mask"
    )
    exec(
        compile(ast.Module(body=[constant, prefill_flags], type_ignores=[]), "<attention-utils>", "exec"),
        utils.__dict__,
    )
    install("vllm.v1.attention.backends.utils", get_dcp_local_seq_lens=local_lengths)
    install(
        "vllm.forward_context", BatchDescriptor=object, get_forward_context=Mock(), is_forward_context_available=Mock()
    )

    def rope(positions):
        values = positions[:, None, None, None].expand(-1, 1, 1, 64).to(torch.bfloat16)
        return values, -values

    install("vllm_ascend.ops.rotary_embedding", get_cos_and_sin_mla=rope)
    load("vllm_ascend.attention.a3_mla_sink", "vllm_ascend/attention/a3_mla_sink.py")
    api = load("vllm_ascend.attention.flashmla", "vllm_ascend/attention/flashmla.py")

    def schedule(lengths, *, cu_seqlens_q, seqused_q, **kwargs):
        return torch.cat((lengths, cu_seqlens_q, seqused_q))

    metadata_op = Mock(side_effect=schedule)

    def attention(query, cache, **kwargs):
        kind = "current" if kwargs["mask_mode"] in (3, 4) else "history"
        events.append((kind, active_stream[0]))
        return paged_attention(query, cache, **kwargs)

    attention_op = Mock(side_effect=attention)
    monkeypatch.setattr(
        api.FlashMLAImpl,
        "load",
        classmethod(lambda cls, config: cls(config, attention_op, metadata_op)),
    )

    def builder(
        *,
        size=8,
        rank=0,
        interleave=1,
        heads=8,
        dtype=torch.float16,
        use_rope=False,
        speculative=True,
        quantized=False,
        query_capacity=None,
        max_requests=8,
        pcp_size=1,
        sliding_window=None,
        a3_adapter=None,
    ):
        impl = SimpleNamespace(
            a3_mla_adapter=a3_adapter,
            num_heads=heads,
            scale=0.125,
            dtype=dtype,
            use_mla_rope=use_rope,
            use_quant_flashmla=quantized,
            sliding_window=sliding_window,
            dcp_size=size,
            dcp_rank=rank,
            pcp_group=SimpleNamespace(world_size=pcp_size),
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave),
                model_config=SimpleNamespace(max_model_len=140000),
                speculative_config=SimpleNamespace(method="dspark") if speculative else None,
            ),
        )
        adapter = None
        if quantized:

            @dataclass(frozen=True)
            class MetadataAdapter:
                config: object

                def build_metadata(self, lengths, cu, used, **bounds):
                    # Model the delivered metadata ABI, not the attention kernel.
                    max_native_query_length = 16
                    assert 1 <= bounds["max_seqlen_q"] <= max_native_query_length
                    return metadata_op(lengths, cu_seqlens_q=cu, seqused_q=used, **bounds)

            adapter = MetadataAdapter(api.FlashMLAConfig(heads, 0.125, return_softmax_lse=True))
        return api.FlashMLAMetadataBuilder(
            impl,
            torch.device("cpu"),
            max_requests,
            torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1),
            adapter=adapter,
            max_query_len=query_capacity,
        )

    class AttentionKind(Enum):
        HISTORY = "history"
        CURRENT = "current"

    context = SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False)
    scope = {
        "torch": torch,
        "torch_npu": SimpleNamespace(npu_scatter_pa_kv_cache=scatter),
        "fused_dcp_lse_combine": combine_outputs,
        "AscendMLAMetadata": object,
        "AscendMLADCPDecodeMetadata": SimpleNamespace,
        "CPKVScope": AttentionKind,
        "_EXTRA_CTX": context,
        "cp_decode_comm_stream": lambda: attn_stream,
        "get_graph_params": Mock(side_effect=AssertionError("FlashMLA must not prepare FIA graph tasks")),
    }
    scope["torch_npu"]._npu_fused_infer_attention_score_get_max_workspace = Mock(
        side_effect=AssertionError("FlashMLA must not query FIA workspace")
    )
    methods = {
        name: load_method("vllm_ascend/attention/context_parallel/mla_cp.py", "AscendMlaDCPImpl", name, scope)
        for name in (
            "_forward_external_flashmla",
            "_prepare_dcp_flashmla_window",
            "_prepare_dcp_flashmla_current",
            "_run_dcp_flashmla_attention",
            "_forward_decode_split_attention",
        )
    }

    methods.update(
        {
            name: load_method("vllm_ascend/attention/context_parallel/common_cp.py", "DCPImplMixin", name, scope)
            for name in ("_local_decode_query", "_merge_dcp_attention_output")
        }
    )

    def bind(impl):
        for name, method in methods.items():
            setattr(impl, name, MethodType(method, impl))
        impl._forward_decode_split_attention = Mock(wraps=impl._forward_decode_split_attention)
        impl._run_dcp_mtp_split_attention_op = Mock(side_effect=AssertionError("FlashMLA must not call FIA"))
        return impl

    return SimpleNamespace(
        builder=builder,
        api=api,
        metadata_op=metadata_op,
        attention_op=attention_op,
        forward=methods["_forward_external_flashmla"],
        bind=bind,
        scope=scope,
        context=context,
        events=events,
        active_stream=active_stream,
        recorded_streams=recorded_streams,
        current_query_storages=current_query_storages,
    )


def draft_metadata_scope():
    """Execute the production draft-metadata helpers without importing the NPU runtime."""
    path = ROOT / "vllm_ascend/worker/v2/spec_decode/draft_metadata.py"
    scope: dict[str, Any] = {}
    exec(compile(ast.parse(path.read_text(encoding="utf-8")), str(path), "exec"), scope)
    return scope


def dspark_metadata_class(parent):
    """Execute the production dispatch hooks without importing the NPU runtime."""
    path = ROOT / "vllm_ascend/worker/v2/spec_decode/dspark/speculator.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendDSparkSpeculator")
    cls.bases = [ast.Name(id="Parent", ctx=ast.Load())]
    cls.body = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in {
            "_build_uniform_attn_metadata",
            "_build_attn_metadata",
            "build_draft_attn_metadatas",
            "_update_draft_attn_metadata",
        }
    ]
    scope = dict(
        Parent=parent,
        AscendAttentionBackend=type("AscendAttentionBackend", (), {}),
        torch=torch,
        np=np,
        Any=Any,
        Mapping=Mapping,
        BatchExecutionDescriptor=SimpleNamespace,
        CUDAGraphMode=SimpleNamespace(FULL="full"),
        AscendAttentionState=SimpleNamespace(ChunkedPrefill="chunked"),
        build_attn_metadata_wrapper=nullcontext,
        build_attn_metadata_factory=lambda *args, **kwargs: nullcontext(),
        active_draft_request_count=draft_metadata_scope()["active_draft_request_count"],
    )
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), scope)
    return scope[cls.name]


def configure_dspark_metadata(spec, provider):
    spec.use_flashmla = provider == "a5"
    spec.use_a3_mla_sink = provider == "a3"
    spec.attn_architecture = "MLA"
    spec.attn_backends = {"draft.0": type("AscendMLABackend", (), {})}
    spec.num_query_per_req = 3
    spec.arange_np = np.arange(9, dtype=np.int32)
    spec.input_batch = SimpleNamespace(num_reqs=2)
    spec._group_causal = True
    spec.input_buffers = SimpleNamespace(positions=torch.arange(6))
    spec.attn_vllm_config = SimpleNamespace(parallel_config=object())
    spec._prepare_draft_dcp_metadata_inputs = lambda *args: (None, torch.zeros(2, dtype=torch.bool))


@pytest.mark.parametrize("provider", ["a3", "a5", "fia"])
def test_graph_refresh_uses_uniform_entry(provider):
    class Parent:
        def _build_uniform_attn_metadata(self, **kwargs):
            return kwargs

    spec = dspark_metadata_class(Parent)()
    configure_dspark_metadata(spec, provider)
    lengths = torch.tensor([23, 11])
    (args,) = spec.build_draft_attn_metadatas(2, lengths)
    assert args["seq_lens_cpu_upper_bound"] is lengths
    assert args["num_query_per_req"] == args["step"] == 3
    assert args["batch_desc"].cg_mode == "full"


@pytest.mark.parametrize("size", [1, 8])
def test_dspark_full_graph_refreshes_schedules_once_per_round(runtime, monkeypatch, size):
    """Regression: target + propose + replay previously submitted six schedules."""
    if size > 1 and not hasattr(runtime.api.FlashMLACurrent, "allocate_split"):
        pytest.skip("requires split-query DCP support")
    a3 = sys.modules["vllm_ascend.attention.a3_mla_sink"]
    calls = []
    monkeypatch.setattr(a3.A3MLAAdapter, "_check_lengths", lambda self, lengths, cu, used: lengths.numel())

    def metadata_op(*args, **kwargs):
        calls.append(args[6])
        return torch.cat((args[6], kwargs["cu_seqlens_q"])).to(torch.uint8)

    adapter = a3.A3MLAAdapter(a3.A3MLAConfig(8, 0.125, dtype=torch.float16), None, metadata_op)
    builder = runtime.builder(size=size, a3_adapter=adapter)
    inputs = common([17, 9], [3, 3], tokens=6)
    flash = builder.build(inputs, 2, 6, False, retain_for_graph=True)
    assert (flash.current is not None) == (size > 1)
    pointers = addresses(flash)
    draft = SimpleNamespace(
        layer_names=["draft.0"], get_metadata_builder=lambda _: SimpleNamespace(use_a3_mla_sink=True)
    )
    target = SimpleNamespace(layer_names=["target.0"], get_metadata_builder=lambda _: object())
    groups = [[target], [draft]]
    filtered = runtime.api.target_attn_groups_without_draft_flashmla(groups, {"draft.0"})
    assert filtered == [[target], []] and groups == [[target], [draft]]

    class Parent:
        arange_np: np.ndarray

        def _build_uniform_attn_metadata(self, batch_desc, num_reqs, num_query_per_req, **kwargs):
            return self._build_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                query_start_loc_np=self.arange_np[: num_reqs + 1] * num_query_per_req,
                **kwargs,
            )

        def _build_attn_metadata(self, **kwargs):
            current = builder.build(inputs, 2, 6, False)
            return {"draft.0": SimpleNamespace(external_flashmla=current)}

    spec = dspark_metadata_class(Parent)()
    configure_dspark_metadata(spec, "a3")
    for lengths in ([23, 11], [7, 0], [31, 13]):
        inputs.seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        runtime.metadata_op.reset_mock()
        calls.clear()
        # Target phase: retained groups must not invoke the draft builder.
        for bucket in filtered:
            for group in bucket:
                assert group is target
        # Upstream propose's unused FULL-graph metadata result is skipped.
        assert (
            spec._build_uniform_attn_metadata(
                num_reqs=2,
                batch_desc=SimpleNamespace(cg_mode="full", num_reqs=2, num_tokens=6),
                num_query_per_req=3,
                seq_lens_cpu_upper_bound=torch.tensor(lengths),
                step=3,
                causal=True,
            )
            is None
        )
        assert not calls and runtime.metadata_op.call_count == 0
        # The real graph-manager entry refreshes the captured buffers once.
        result = spec.build_draft_attn_metadatas(2, torch.tensor(lengths))[0]["draft.0"].external_flashmla
        assert result is flash and addresses(result) == pointers
        assert len(calls) == (2 if size > 1 else 1)
        expected = (
            [sum(t % size == 0 for t in range(max(0, length - 3))) for length in lengths] if size > 1 else list(lengths)
        )
        assert result.cache_lens[:2].tolist() == expected
        assert result.used_q[:2].tolist() == [3, 3 if lengths[1] else 0]


@pytest.mark.parametrize("provider", ["a3", "a5", "fia"])
@pytest.mark.parametrize("mode", ["full", "piecewise", "eager"])
def test_dspark_metadata_dispatch_preserves_non_full_and_fia(provider, mode):
    calls = []

    class Parent:
        def _build_uniform_attn_metadata(self, batch_desc, **kwargs):
            calls.append(kwargs)
            return {"draft.0": SimpleNamespace(external_flashmla=None, decode=SimpleNamespace())}

    spec = dspark_metadata_class(Parent)()
    configure_dspark_metadata(spec, provider)
    result = spec._build_uniform_attn_metadata(
        batch_desc=SimpleNamespace(cg_mode=mode, num_reqs=2, num_tokens=6),
        num_reqs=2,
        num_query_per_req=3,
        seq_lens_cpu_upper_bound=torch.tensor([17, 9]),
        step=3,
    )
    skipped = mode == "full" and provider == "a3"
    assert (result is None) == skipped
    assert len(calls) == int(not skipped)
    if calls:
        assert calls[0]["num_query_per_req"] == calls[0]["step"] == 3


def test_target_group_filter_keeps_other_backends_mixed_and_empty_groups(runtime):
    def group(names, **builder_flags):
        return SimpleNamespace(layer_names=names, get_metadata_builder=lambda _: SimpleNamespace(**builder_flags))

    fia = group(["draft.fia"])
    a5 = group(["draft.a5"], use_a3_mla_sink=False, flashmla_state=object())
    mixed = group(["target", "draft.mixed"], use_a3_mla_sink=True)
    empty = group([], use_a3_mla_sink=True)
    groups = [[fia, a5, mixed], [], [empty]]
    draft_names = {"draft.fia", "draft.a5", "draft.mixed"}
    assert runtime.api.target_attn_groups_without_draft_flashmla(groups, draft_names) is groups


def common(lengths, queries, *, tokens=None, causal=True):
    boundaries = [0]
    for length in queries:
        boundaries.append(boundaries[-1] + length)
    actual = boundaries[-1]
    return SimpleNamespace(
        seq_lens=torch.tensor(lengths, dtype=torch.int32),
        query_start_loc=torch.tensor(boundaries, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor(boundaries, dtype=torch.int32),
        block_table_tensor=torch.tensor([[0, 1, 2]] * len(lengths), dtype=torch.int32),
        slot_mapping=torch.full((actual,), -1, dtype=torch.int64),
        positions=torch.arange(actual),
        num_actual_tokens=actual,
        num_input_tokens=tokens or actual,
        causal=causal,
    )


@pytest.mark.parametrize("pcp_size,dcp_size,heads", [(1, 8, 12), (8, 8, 96), (8, 1, 96)])
def test_replicated_pcp_queries_keep_distinct_history_heads(runtime, pcp_size, dcp_size, heads):
    builder = runtime.builder(size=dcp_size, pcp_size=pcp_size, heads=heads, interleave=1536)
    flash = builder.build(common([3080], [3], tokens=4), 1, 3, False)
    assert flash.query.shape == (4, 96, 576)
    assert flash.adapter.config.num_heads == 96
    assert builder.dcp_size == dcp_size
    expected_history = 1536 if dcp_size > 1 else 3080
    if dcp_size > 1:
        assert flash.current is not None
        assert flash.current.query.shape == (4, heads, 576)
    assert flash.cache_lens[0].item() == expected_history


@pytest.mark.parametrize(
    "causal,speculative,interleave,rank",
    [
        (True, True, 1, 0),
        (True, True, 4, 1),
        (True, True, 128, 7),
        (True, False, 4, 1),
        (False, True, 128, 7),
        (False, False, 1, 0),
    ],
)
def test_visibility_uses_global_history_before_sharding(runtime, causal, speculative, interleave, rank):
    builder = runtime.builder(rank=rank, interleave=interleave, speculative=speculative)
    split = causal and speculative
    lengths = [1031, 3, 132, 0]
    queries = [4, 3, 2, 1] if speculative else [1, 1, 1, 1]
    inputs = common(lengths, queries, tokens=16, causal=causal)
    flash = builder.build(inputs, 4, sum(queries), False)
    expected = []
    for length, query in zip(lengths, queries):
        visible = max(0, length - query) if split else length
        expected.append(sum(token // interleave % 8 == rank for token in range(visible)))
    assert flash.cache_lens[:4].tolist() == expected
    assert not flash.cache_lens[4:].any()
    assert flash.query.shape == (16, 64, 576)
    assert flash.adapter.config.mask_mode == 0
    assert flash.adapter.config.return_softmax_lse
    torch.testing.assert_close(flash.schedule, torch.cat((flash.cache_lens, flash.cu, flash.used_q)))
    if split:
        assert flash.current is not None
        assert flash.current.query.shape == (16, 8, 576)
        assert flash.current.slots.tolist() == [0, 1, 2, 3, 128, 129, 130, 256, 257] + [-1] * 7
        assert flash.current.adapter.config.mask_mode == 3
        torch.testing.assert_close(flash.current.schedule, torch.cat((flash.used_q, flash.cu, flash.used_q)))
    else:
        assert flash.current is None


def addresses(flash):
    tensors = {key: value for key, value in vars(flash).items() if isinstance(value, torch.Tensor)}
    if flash.current is not None:
        tensors.update(
            {f"current.{key}": value for key, value in vars(flash.current).items() if isinstance(value, torch.Tensor)}
        )
    return {key: value.data_ptr() for key, value in tensors.items()}


@pytest.mark.parametrize("causal,rank", [(True, 3), (False, 7)])
def test_metadata_refresh_reuses_device_rank(runtime, monkeypatch, causal, rank):
    builder = runtime.builder(rank=rank, interleave=4)
    rank_tensors = []

    def partition(lengths, *, dcp_size, dcp_rank, cp_kv_cache_interleave_size):
        # vLLM's int branch constructs a device tensor and synchronizes H2D.
        assert isinstance(dcp_rank, torch.Tensor)
        assert dcp_rank.dtype == torch.int32
        assert dcp_rank.device == lengths.device
        assert dcp_rank.ndim == 0
        assert dcp_rank.item() == rank
        rank_tensors.append(dcp_rank)
        return local_lengths(
            lengths,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
        )

    monkeypatch.setitem(builder.build.__globals__, "get_dcp_local_seq_lens", partition)
    for step, capacity in enumerate((4, 8, 4)):
        lengths = [35 + step, 130 + step]
        inputs = common(lengths, [2, 2], tokens=capacity, causal=causal)
        # All host inputs and builder constants already exist before refresh.
        with monkeypatch.context() as guard:
            guard.setattr(torch, "tensor", Mock(side_effect=AssertionError("tensor construction during refresh")))
            flash = builder.build(inputs, 2, 4, False, retain_for_graph=True)
        visible = [length - 2 if causal else length for length in lengths]
        expected = [sum(token // 4 % 8 == rank for token in range(length)) for length in visible]
        assert flash.cache_lens[:2].tolist() == expected
    assert len(rank_tensors) == 3
    assert all(tensor is rank_tensors[0] for tensor in rank_tensors)


@pytest.mark.parametrize("speculative,rank", [(False, 0), (True, 7)])
def test_single_token_replay_keeps_configured_split_and_buffer_addresses(runtime, monkeypatch, speculative, rank):
    builder = runtime.builder(rank=rank, speculative=speculative, use_rope=True)
    inputs = common([9, 1], [1, 1], tokens=4)
    flash = builder.build(inputs, 2, 2, False, retain_for_graph=True)
    assert (flash.current is not None) is speculative
    pointers = addresses(flash)
    schedule = flash.schedule.clone()
    runtime.metadata_op.reset_mock()
    inputs.seq_lens.copy_(torch.tensor([17, 0]))
    inputs.positions.add_(8)
    inputs.slot_mapping.copy_(torch.arange(2))
    torch.testing.assert_close(flash.schedule, schedule)

    def forbidden(*args, **kwargs):
        pytest.fail("device metadata refresh must not read back tensors")

    with monkeypatch.context() as patch:
        for method in ("item", "tolist", "cpu", "numpy", "__bool__"):
            patch.setattr(torch.Tensor, method, forbidden)
        same = builder.build(inputs, 2, 2, False)

    assert same is flash
    visible = 16 if speculative else 17
    expected_length = sum(token % 8 == rank for token in range(visible))
    assert flash.cache_lens.tolist() == [expected_length, 0, 0, 0, 0]
    assert flash.used_q.tolist() == [1, 0, 0, 0, 0]
    assert flash.token_live.tolist() == [True, False, False, False]
    assert flash.slots.tolist() == [0, -1, -1, -1]
    assert flash.positions.tolist() == [8, 9, 0, 0]
    torch.testing.assert_close(flash.cos[:, 0, 0, 0], flash.positions.to(flash.cos.dtype))
    torch.testing.assert_close(flash.sin, -flash.cos)
    if flash.current is not None:
        assert flash.current.slots.tolist() == [0, -1, -1, -1]
        torch.testing.assert_close(flash.current.schedule, torch.cat((flash.used_q, flash.cu, flash.used_q)))
    assert flash.adapter.config.num_heads == 64
    assert flash.adapter.config.mask_mode == 0
    assert flash.adapter.config.return_softmax_lse
    assert runtime.metadata_op.call_count == (2 if speculative else 1)
    assert addresses(flash) == pointers
    assert (flash.current is not None) is speculative
    torch.testing.assert_close(flash.schedule, torch.cat((flash.cache_lens, flash.cu, flash.used_q)))


@pytest.mark.parametrize("pcp_size", [1, 2])
@pytest.mark.parametrize("masked", [False, True])
def test_history_mask_reaches_exchange_before_current_merge(runtime, monkeypatch, pcp_size, masked):
    impl = runtime.bind(
        SimpleNamespace(
            dcp_size=2,
            tp_group=SimpleNamespace(world_size=1, unique_name="tp"),
            dcp_group=SimpleNamespace(unique_name="dcp"),
            pcp_group=SimpleNamespace(world_size=pcp_size, unique_name="pcp"),
        )
    )
    history = torch.full((2, 2, 512), 18.0)
    lse = torch.zeros(2, 2, 1)
    mask = torch.tensor([True, False]) if masked else None

    def exchange(output, stats, size, dim, group, pcp=None, *, defer_combine, output_mask=None):
        assert defer_combine and dim == 1
        assert (size, group, pcp) == ((1, "tp", "pcp") if pcp_size == 2 else (2, "dcp", None))
        output, stats = output[:, : 2 // size], stats[:, : 2 // size]
        if output_mask is not None:
            stats = stats.masked_fill(output_mask[:, None, None], -torch.inf)
        # The other source rank supplies valid history for both tokens.
        return [output, torch.full_like(output, 8.0)], [stats, torch.zeros_like(stats)]

    fused = Mock(side_effect=exchange)
    monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_fused", fused, raising=False)
    recv = impl._merge_dcp_attention_output(history, lse, defer_combine=True, output_mask=mask)
    current = torch.full_like(recv[0][0], 4.0)
    actual = combine_outputs(
        recv, 512, scatter_dim=1, local_output=current, local_lse=torch.zeros_like(current[..., :1])
    )
    # Equal finite LSEs give each valid contribution equal weight.
    expected = torch.full_like(actual, 10.0)
    if masked:
        expected[0] = 6.0
    torch.testing.assert_close(actual, expected)
    assert fused.call_args.kwargs.get("output_mask") is mask


def test_current_pages_cross_physical_blocks_and_eager_does_not_retain(runtime):
    builder = runtime.builder()
    flash = builder.build(common([260, 133], [130, 129]), 2, 259, True)
    assert flash.current.slots.tolist() == list(range(130)) + list(range(256, 385))
    assert flash.current.block_table[:2, :2].tolist() == [[0, 1], [2, 3]]
    assert builder.buffers == {}


@pytest.mark.parametrize("causal", [True, False])
def test_dcp_one_keeps_original_single_attention_contract(runtime, causal):
    builder = runtime.builder(size=1)
    flash = builder.build(common([9], [2], tokens=4, causal=causal), 1, 2, False)
    assert flash.current is None
    assert flash.query.shape == (4, 8, 576)
    assert flash.cache_lens.tolist() == [9, 0, 0, 0, 0]
    assert flash.adapter.config.mask_mode == (3 if causal else 0)
    assert not flash.adapter.config.return_softmax_lse


def test_noncausal_draft_metadata_ignores_rejected_cpu_upper_bound(runtime):
    builder = runtime.builder(size=1)
    metadata = common([87], [7], causal=False)
    metadata.seq_lens_cpu_upper_bound = torch.tensor([91], dtype=torch.int32)
    metadata.seq_lens_cpu = metadata.seq_lens_cpu_upper_bound
    first = builder.build(metadata, 1, 7, False)
    assert first.cache_lens[0] == 87
    metadata.seq_lens_cpu_upper_bound.fill_(9999)
    second = builder.build(metadata, 1, 7, False)
    assert second.cache_lens[0] == 87


@pytest.mark.parametrize(
    "causal,speculative,interleave,dtype,capturing,placeholder_descale",
    [
        (True, False, 1, torch.float16, False, False),
        (True, False, 128, torch.bfloat16, True, False),
        (True, True, 4, torch.float16, False, False),
        (True, True, 128, torch.bfloat16, True, False),
        (False, True, 1, torch.bfloat16, False, False),
        (False, True, 4, torch.float16, True, True),
    ],
)
def test_forward_matches_dense_with_strided_history_and_empty_ranks(
    runtime, monkeypatch, causal, speculative, interleave, dtype, capturing, placeholder_descale
):
    runtime.context.capturing = capturing
    torch.manual_seed(41)
    size, local_heads, tokens = 8, 8, 5
    split = causal and speculative
    queries = [3, 1] if speculative else [1, 1]
    histories = [257, 0]
    lengths = [history + query for history, query in zip(histories, queries)]
    keys = [torch.randn(length, 576, dtype=dtype) * 0.2 for length in lengths]
    query = torch.randn(tokens, size * local_heads, 576, dtype=dtype) * 0.2
    current_kv = torch.zeros(tokens, 1, 576, dtype=dtype)
    start = 0
    for sequence, qlen in zip(keys, queries):
        current_kv[start : start + qlen, 0] = sequence[-qlen:]
        start += qlen
    flashes, caches, partials = [], [], []
    for rank in range(size):
        builder = runtime.builder(rank=rank, interleave=interleave, dtype=dtype, speculative=speculative)
        inputs = common(lengths, queries, tokens=tokens, causal=causal)
        inputs.block_table_tensor.copy_(torch.tensor([[1, 3, 5], [2, 4, 6]]))
        flash = builder.build(inputs, 2, sum(queries), False)
        # Nonzero storage offset and padding between physical pages.
        stride = 128 * 576 + 32
        backing = torch.full((8 * stride + 64,), 17.0, dtype=dtype)
        cache = backing.as_strided((8, 128, 1, 576), (stride, 576, 576, 1), 32)
        for request, sequence in enumerate(keys):
            owners = torch.arange(sequence.shape[0]) // interleave % size
            local = sequence[owners == rank]
            for index, row in enumerate(local):
                block = int(inputs.block_table_tensor[request, index // 128])
                cache[block, index % 128, 0].copy_(row)
        flash.query.copy_(query)
        partials.append(
            flash.adapter.attention(
                flash.query,
                cache,
                block_table=flash.block_table,
                cache_seqlens=flash.cache_lens,
                cu_seqlens_q=flash.cu,
                seqused_q=flash.used_q,
                metadata=flash.schedule,
                attn_mask=None,
            )
        )
        flashes.append(flash)
        caches.append((cache, backing, backing.clone()))

    expected = torch.zeros(tokens, size * local_heads, 512, dtype=torch.float64)
    start = 0
    for sequence, history, qlen in zip(keys, histories, queries):
        for offset in range(qlen):
            visible = history + offset + 1 if causal else sequence.shape[0]
            scores = query[start + offset].double() @ sequence[:visible].double().T * 0.125
            expected[start + offset] = scores.softmax(-1) @ sequence[:visible, :512].double()
        start += qlen
    for rank, flash in enumerate(flashes):
        owned = slice(rank * local_heads, (rank + 1) * local_heads)

        def exchange(
            output, lse, world_size, scatter_dim, group, *, defer_combine, owned=owned, rank=rank, flash=flash
        ):
            assert (world_size, scatter_dim, group, defer_combine) == (size, 1, "cpu-dcp", True)
            runtime.events.append(("exchange", runtime.active_stream[0]))
            assert output.shape == (tokens, 64, 512) and lse.shape == (tokens, 64, 1)
            expected_output, expected_lse = partials[rank]
            torch.testing.assert_close(output, expected_output.transpose(0, 1))
            torch.testing.assert_close(lse, expected_lse.transpose(0, 1).unsqueeze(-1))
            return (
                [out[owned].transpose(0, 1) for out, _ in partials],
                [stats[owned].transpose(0, 1).unsqueeze(-1) for _, stats in partials],
            )

        monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_fused", exchange, raising=False)

        def combine(recv, head_dim, *, scatter_dim, local_output=None, local_lse=None):
            assert runtime.events[-1] == (("wait", "main", "attn") if split else ("exchange", "main"))
            assert (local_output is not None) == split
            assert (local_lse is not None) == split
            runtime.events.append(("merge", runtime.active_stream[0]))
            return combine_outputs(
                recv, head_dim, scatter_dim=scatter_dim, local_output=local_output, local_lse=local_lse
            )

        combined = Mock(side_effect=combine)
        runtime.scope["fused_dcp_lse_combine"] = combined

        def project(latent):
            runtime.events.append(("project", runtime.active_stream[0]))
            return latent

        impl = runtime.bind(
            SimpleNamespace(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                num_kv_heads=1,
                num_heads=local_heads,
                use_quant_flashmla=False,
                dcp_size=size,
                dcp_rank=rank,
                dcp_group=SimpleNamespace(unique_name="cpu-dcp"),
                _v_up_proj_batch_major=Mock(side_effect=project),
            )
        )
        preprocessed = SimpleNamespace(
            ql_nope=query[..., :512],
            q_pe=query[..., 512:],
            dequant_scale_q_nope=torch.zeros(1) if placeholder_descale else None,
            current_k_nope=current_kv[..., :512] if split else None,
            current_k_pe=current_kv[..., 512:] if split else None,
        )
        cache, backing, snapshot = caches[rank]
        runtime.events.clear()
        runtime.recorded_streams.clear()
        runtime.attention_op.reset_mock()
        runtime.current_query_storages.clear()
        if split:
            runtime.current_query_storages.add(flash.current.query.untyped_storage().data_ptr())
        # Production external metadata has no FIA CPU length mirrors.
        decode = SimpleNamespace(cp_history_seq_len=None, actual_seq_lengths_q=None)
        result = runtime.forward(impl, preprocessed, cache, SimpleNamespace(external_flashmla=flash, decode=decode))
        impl._forward_decode_split_attention.assert_called_once()
        impl._run_dcp_mtp_split_attention_op.assert_not_called()
        combined.assert_called_once()
        impl._v_up_proj_batch_major.assert_called_once()
        assert runtime.attention_op.call_count == (2 if split else 1)
        if split:
            assert runtime.events == [
                ("history", "main"),
                ("scatter", "main"),
                ("query_copy", "main"),
                ("query_copy", "main"),
                ("record", "main"),
                ("wait", "attn", "main"),
                ("current", "attn"),
                ("record", "attn"),
                ("exchange", "main"),
                ("wait", "main", "attn"),
                ("merge", "main"),
                ("project", "main"),
            ]
            for tensor in (
                flash.current.query,
                flash.current.cache,
                flash.current.schedule,
                flash.current.block_table,
                flash.current.slots,
                flash.current.attn_mask,
                flash.cu,
                flash.used_q,
                flash.token_live,
            ):
                assert any(held is tensor and stream.name == "attn" for held, stream in runtime.recorded_streams)
            outputs_on_main = [tensor for tensor, stream in runtime.recorded_streams if stream.name == "main"]
            assert [tuple(tensor.shape) for tensor in outputs_on_main] == [
                (tokens, local_heads, 512),
                (tokens, local_heads, 1),
            ]
        else:
            assert runtime.events == [("history", "main"), ("exchange", "main"), ("merge", "main"), ("project", "main")]
            assert not runtime.recorded_streams
        tolerance = 8e-4 if dtype == torch.bfloat16 else 1e-4
        # Unused query outputs are outside the attention result contract.
        torch.testing.assert_close(
            result[flash.token_live].double(), expected[flash.token_live, owned], atol=tolerance, rtol=0.02
        )
        assert torch.equal(backing, snapshot)  # Forward never repacks or writes persistent history.
        cache_call = runtime.attention_op.call_args_list[-2 if split else -1]
        assert cache_call.args[1] is cache
    runtime.scope["get_graph_params"].assert_not_called()
    runtime.scope["torch_npu"]._npu_fused_infer_attention_score_get_max_workspace.assert_not_called()


@pytest.mark.parametrize("causal", [False, True])
def test_a3_dcp_defers_normalization_to_matching_consumers(runtime, monkeypatch, causal):
    if not hasattr(runtime.api.FlashMLACurrent, "allocate_split"):
        pytest.skip("requires split-query DCP support")
    a3 = sys.modules["vllm_ascend.attention.a3_mla_sink"]
    monkeypatch.setattr(a3.A3MLAAdapter, "_check_lengths", lambda self, lengths, cu, used: lengths.numel())

    def provider(q, *args, **kwargs):
        tokens, heads = q.shape[:2]
        return torch.ones(tokens, heads, 512, dtype=q.dtype), torch.zeros(heads, tokens), None, None

    adapter = a3.A3MLAAdapter(
        a3.A3MLAConfig(8, 0.125, dtype=torch.bfloat16),
        provider,
        lambda *args, **kwargs: torch.zeros(32, dtype=torch.uint8),
    )
    flash = runtime.builder(size=2, dtype=torch.bfloat16, a3_adapter=adapter).build(
        common([1, 3], [1, 1], tokens=4, causal=causal),
        2,
        2,
        False,
    )
    cache = adapter.allocate_cache(8, device="cpu")
    exchanged = object()

    def exchange(output, lse, *args, output_mask, **kwargs):
        assert output_mask is flash.output_mask
        assert torch.all(output == 1) and torch.all(lse == 0)
        assert kwargs["defer_combine"]
        return exchanged

    def combine(recv, *args, local_output, local_lse, local_output_mask=None, **kwargs):
        assert recv is exchanged
        if causal:
            assert local_output_mask is flash.current.output_mask
            assert torch.all(local_output == 1) and torch.all(local_lse == 0)
            assert local_output_mask.tolist() == [False, False, True, True]
        else:
            assert local_output is local_lse is local_output_mask is None
        return torch.zeros(4, 8, 512, dtype=torch.bfloat16)

    def forbidden_mask(*args, **kwargs):
        pytest.fail("DCP attention must not launch standalone output normalization")

    monkeypatch.setattr(torch.Tensor, "masked_fill_", forbidden_mask)
    monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_fused", exchange, raising=False)
    runtime.scope["fused_dcp_lse_combine"] = combine
    impl = runtime.bind(
        SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_kv_heads=1,
            num_heads=8,
            dcp_size=2,
            dcp_rank=0,
            dcp_group=SimpleNamespace(unique_name="cpu-dcp"),
            use_a3_mla_sink=True,
            use_quant_flashmla=False,
            _v_up_proj_batch_major=lambda value: value,
        )
    )
    assert flash.query is None
    if causal:
        assert flash.current.query is None
    preprocessed = SimpleNamespace(
        ql_nope=torch.zeros(4, 16, 512, dtype=torch.bfloat16),
        q_pe=torch.zeros(4, 16, 64, dtype=torch.bfloat16),
        dequant_scale_q_nope=None,
        current_k_nope=torch.zeros(4, 1, 512, dtype=torch.bfloat16),
        current_k_pe=torch.zeros(4, 1, 64, dtype=torch.bfloat16),
    )
    runtime.forward(impl, preprocessed, cache, SimpleNamespace(external_flashmla=flash, decode=SimpleNamespace()))
    assert not any(event[0] == "query_copy" for event in runtime.events)
    if causal:
        assert any(t is flash.current.output_mask and stream.name == "attn" for t, stream in runtime.recorded_streams)


def test_dcp_rejects_legacy_graph_parameter_updates():
    update = load_method(
        "vllm_ascend/attention/context_parallel/mla_cp.py", "AscendMlaDCPImpl", "update_graph_params", {}
    )
    with pytest.raises(NotImplementedError, match="UpdatableGraph"):
        update(None, None, 4)


@pytest.mark.parametrize("bad_lse", ["layout", "dtype"])
def test_dcp_rejects_incompatible_lse_contract(runtime, bad_lse):
    flash = runtime.builder().build(common([1], [1]), 1, 1, False)
    output = torch.zeros(64, 1, 512, dtype=torch.float16)
    lse = torch.zeros(1, 64) if bad_lse == "layout" else torch.zeros(64, 1, dtype=torch.float16)
    runtime.attention_op.side_effect = None
    runtime.attention_op.return_value = output, lse
    with pytest.raises(ValueError, match="softmax_lse"):
        flash.adapter.attention(
            flash.query,
            torch.zeros(1, 128, 1, 576, dtype=torch.float16),
            block_table=flash.block_table,
            cache_seqlens=flash.cache_lens,
            cu_seqlens_q=flash.cu,
            seqused_q=flash.used_q,
            metadata=flash.schedule,
        )


def test_quant_dcp_split_uses_matching_query_heads_and_descales_on_rank_one(runtime):
    tokens, local_heads, rank = 3, 4, 1
    heads, latent, rope = local_heads * 2, 512, 64
    query = (
        torch.arange(heads, dtype=torch.float32)
        .view(1, heads, 1)
        .expand(tokens, heads, latent + rope)
        .to(torch.float8_e4m3fn)
    )
    scales = torch.arange(1, tokens * heads + 1, dtype=torch.float32).reshape(tokens, heads)
    kv_scale = torch.tensor([0.125])
    current_kv = torch.ones(tokens, 1, latent + rope, dtype=query.dtype)
    cache = torch.zeros(1, 128, 1, latent + rope, dtype=query.dtype)
    output = torch.zeros(heads, tokens, latent, dtype=torch.bfloat16)
    lse = torch.zeros(heads, tokens, dtype=torch.float32)
    history = Mock(return_value=(output, lse))
    current = Mock(return_value=(output[:local_heads], lse[:local_heads]))
    flash = SimpleNamespace(
        query=torch.empty_like(query),
        adapter=SimpleNamespace(attention=history),
        schedule=torch.zeros(1),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        cache_lens=torch.tensor([tokens], dtype=torch.int32),
        cu=torch.tensor([0, tokens], dtype=torch.int32),
        used_q=torch.tensor([tokens], dtype=torch.int32),
        token_live=torch.ones(tokens, dtype=torch.bool),
        current=SimpleNamespace(
            query=torch.empty_like(query[:, :local_heads, :]),
            cache=torch.zeros_like(cache),
            adapter=SimpleNamespace(attention=current),
            schedule=torch.zeros(1),
            block_table=torch.zeros(1, 1, dtype=torch.int32),
            slots=torch.arange(tokens),
            attn_mask=None,
        ),
    )
    impl = runtime.bind(
        SimpleNamespace(
            num_heads=local_heads,
            num_kv_heads=1,
            kv_lora_rank=latent,
            qk_rope_head_dim=rope,
            dcp_rank=rank,
            use_quant_flashmla=True,
            fak_descale_float=kv_scale,
            _v_up_proj_batch_major=lambda value: value,
        )
    )
    impl._merge_dcp_attention_output = Mock()
    runtime.scope["fused_dcp_lse_combine"] = Mock()

    impl._forward_decode_split_attention(
        query[..., :latent],
        query[..., latent:],
        cache,
        None,
        current_kv[..., :latent],
        current_kv[..., latent:],
        128,
        SimpleNamespace(external_flashmla=flash, decode=None),
        q_descale=scales,
    )

    history.assert_called_once()
    current.assert_called_once()
    local = slice(rank * local_heads, (rank + 1) * local_heads)
    torch.testing.assert_close(history.call_args.args[0].float(), query.float())
    torch.testing.assert_close(history.call_args.kwargs["q_descale"], scales)
    torch.testing.assert_close(current.call_args.args[0].float(), query[:, local].float())
    torch.testing.assert_close(current.call_args.kwargs["q_descale"], scales[:, local])
    assert history.call_args.kwargs["k_descale"].data_ptr() == kv_scale.data_ptr()
    assert current.call_args.kwargs["k_descale"].data_ptr() == kv_scale.data_ptr()
    assert current.call_args.kwargs["q_descale"].is_contiguous()


def test_causal_target_and_noncausal_draft_do_not_share_schedules(runtime):
    builder = runtime.builder()
    target = builder.build(common([9], [2], tokens=4), 1, 2, False, retain_for_graph=True)
    draft = builder.build(common([9], [2], tokens=4, causal=False), 1, 2, False, retain_for_graph=True)
    assert target is not draft
    assert target.schedule.data_ptr() != draft.schedule.data_ptr()
    assert target.current is not None and draft.current is None
    assert target.cache_lens[0] == 1 and draft.cache_lens[0] == 2


def test_band_replay_refreshes_valid_query_prefix_and_write_slots(runtime):
    builder = runtime.builder(size=1, heads=12, dtype=torch.bfloat16, sliding_window=1024)
    inputs = common([1028], [8])
    inputs.slot_mapping = torch.arange(1020, 1028)
    flash = builder.build(inputs, 1, 8, False, retain_for_graph=True)
    original_addresses = addresses(flash)
    assert flash.used_q[0] == 8

    # Same captured rows, but only four queries now belong to the draft.
    with builder.limit_query_positions(torch.tensor([1024]), 1028):
        replay = builder.build(inputs, 1, 8, False)
    assert replay is flash and addresses(replay) == original_addresses
    assert replay.cu[:2].tolist() == [0, 8]
    assert replay.used_q[0] == 4 and replay.cache_lens[0] == 1028
    assert replay.slots.tolist() == [1020, 1021, 1022, 1023, -1, -1, -1, -1]
    assert replay.attn_mask is builder.attn_mask
    metadata_kwargs = runtime.metadata_op.call_args.kwargs
    assert (metadata_kwargs["mask_mode"], metadata_kwargs["win_left"], metadata_kwargs["win_right"]) == (4, 1023, 0)

    # A fully clipped request keeps its physical rows; the next ordinary build recovers all eight.
    with builder.limit_query_positions(torch.tensor([1029]), 1028):
        empty = builder.build(inputs, 1, 8, False)
        assert empty.cu[:2].tolist() == [0, 8] and not empty.used_q.any()
        assert not empty.cache_lens.any() and (empty.slots == -1).all()
    assert builder.build(inputs, 1, 8, False).used_q[0] == 8


@pytest.mark.parametrize("causal", [False, True])
def test_quant_metadata_uses_request_capacity_not_padded_batch(runtime, causal):
    builder = runtime.builder(quantized=True, query_capacity=4, max_requests=64)
    inputs = common([4] * 64, [4] * 64, tokens=256, causal=causal)
    cu_before = inputs.query_start_loc_cpu.clone()
    flash = builder.build(inputs, 64, 256, False, retain_for_graph=True)
    original_addresses = addresses(flash)
    torch.testing.assert_close(inputs.query_start_loc_cpu, cu_before)
    assert flash.used_q[:64].tolist() == [4] * 64
    assert not flash.used_q[64:].any()
    for call in runtime.metadata_op.call_args_list:
        assert call.kwargs["max_seqlen_q"] == 4
        assert call.kwargs["max_seqlen_kv"] in (4, 140000)

    # Same captured storage, fewer live tokens, and empty sharded history.
    shorter = common([3] * 64, [3] * 64, tokens=256, causal=causal)
    replay = builder.build(shorter, 64, 192, False)
    assert replay is flash and addresses(replay) == original_addresses
    assert replay.used_q[:64].tolist() == [3] * 64
    assert not replay.used_q[64:].any()
    assert replay.cu[-1].item() == 256 and replay.cu.diff().max().item() == 4
    if causal:
        assert not replay.cache_lens.any()
        assert replay.current is not None
    empty = builder.build(common([0] * 64, [0] * 64, tokens=256, causal=causal), 64, 0, False)
    assert empty is flash and not empty.used_q.any() and not empty.cache_lens.any()
    assert empty.cu[-1].item() == 256 and empty.cu.diff().max().item() == 4


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_quant_metadata_splits_dspark7_graph_padding_on_replay(runtime, dcp_size):
    builder = runtime.builder(size=dcp_size, quantized=True, query_capacity=8)
    full = builder.build(common([32] * 4, [7] * 4, tokens=28), 4, 28, False, retain_for_graph=True)
    original_addresses = addresses(full)

    inputs = common([32], [7], tokens=28)
    inputs.slot_mapping.copy_(torch.arange(25, 32))
    sparse = builder.build(inputs, 1, 7, False)

    assert sparse is full and addresses(sparse) == original_addresses
    assert sparse.cu[:5].tolist() == [0, 7, 14, 21, 28]
    assert torch.all(sparse.cu[4:] == 28)
    assert sparse.used_q[0].item() == 7 and not sparse.used_q[1:].any()
    assert not sparse.cache_lens[1:].any()
    torch.testing.assert_close(sparse.slots[:7], inputs.slot_mapping)
    assert torch.all(sparse.slots[7:] == -1)
    torch.testing.assert_close(sparse.schedule, torch.cat((sparse.cache_lens, sparse.cu, sparse.used_q)))
    if sparse.current is not None:
        assert torch.all(sparse.current.slots[7:] == -1)
        torch.testing.assert_close(sparse.current.schedule, torch.cat((sparse.used_q, sparse.cu, sparse.used_q)))


def test_quant_metadata_respects_batch_limit_when_reserving_padding_rows(runtime, monkeypatch):
    builder = runtime.builder(size=1, quantized=True, query_capacity=2, max_requests=8)
    monkeypatch.setitem(builder.build.__func__.__globals__, "FLASHMLA_MAX_BATCH_SIZE", 9)
    captured = builder.build(common([32] * 8, [2] * 8), 8, 16, False, retain_for_graph=True)
    assert captured.used_q.numel() == 9

    replay = builder.build(common([32] * 4, [2] * 4, tokens=16), 4, 8, False)
    assert replay is captured and replay.cu.diff().max().item() == 2
    replay_cu = replay.cu.clone()

    with pytest.raises(ValueError, match="metadata batch limit"):
        builder.build(common([32] * 8, [1] * 8, tokens=16), 8, 8, False)
    torch.testing.assert_close(captured.cu, replay_cu)


def test_quant_metadata_excludes_mixed_prefill_and_padding(runtime):
    builder = runtime.builder(quantized=True, query_capacity=4, max_requests=64)
    inputs = common([4, 128], [4, 128], causal=False)
    inputs.max_query_len = 128  # Prefill is handled by FIA, not this decode adapter.
    flash = builder.build(inputs, 1, 4, True)
    assert flash.used_q.tolist() == [4, 0]
    assert all(c.kwargs["max_seqlen_q"] == 4 for c in runtime.metadata_op.call_args_list)


@pytest.mark.parametrize("length", [5, 17])
def test_quant_metadata_rejects_actual_query_above_capacity(runtime, length):
    builder = runtime.builder(quantized=True, query_capacity=4)
    with pytest.raises(ValueError, match="per-request capacity"):
        builder.build(common([length], [length]), 1, length, False)
    runtime.metadata_op.assert_not_called()


@pytest.mark.parametrize("capacity", [None, 0, -1, True])
def test_quant_metadata_requires_positive_request_capacity(runtime, capacity):
    with pytest.raises(ValueError, match="positive per-request"):
        runtime.builder(quantized=True, query_capacity=capacity)


@pytest.mark.parametrize("heads", [12, 48, 96])
def test_quant_adapter_class_constraints_and_native_abi(runtime, heads):
    config_type, impl_type = runtime.api.QuantFlashMLAConfig, runtime.api.QuantFlashMLAImpl
    config = config_type(heads, 0.125, mask_mode=config_type.NON_CAUSAL_MASK_MODE, return_softmax_lse=True)
    assert config.quant_mode == 1
    assert config_type.NUM_KV_HEADS == 1 and config_type.METADATA_PLANES == 2
    for kwargs in (dict(num_heads=3), dict(quant_mode=2), dict(mask_mode=1)):
        with pytest.raises(ValueError):
            config_type(**dict(dict(num_heads=heads, softmax_scale=0.125), **kwargs))
    meta = torch.zeros((2, 64), dtype=torch.int32)
    operation = Mock(
        return_value=(torch.zeros(heads, 2, 512, dtype=torch.bfloat16), torch.zeros(heads, 2, dtype=torch.float32))
    )
    metadata = Mock(return_value=meta)
    adapter = impl_type(config, operation, metadata)
    lengths = torch.tensor([0, 4], dtype=torch.int32)
    cu = torch.tensor([0, 1, 2], dtype=torch.int32)
    used = torch.ones(2, dtype=torch.int32)
    adapter.build_metadata(lengths, cu, used, max_seqlen_q=4, max_seqlen_kv=140000)
    assert metadata.call_args.args[1:] == (heads, 1, 1)
    assert metadata.call_args.kwargs["max_seqlen_q"] == 4
    q = torch.zeros(2, heads, 576, dtype=torch.float8_e4m3fn)
    cache = torch.zeros(1, 128, 1, 576, dtype=torch.float8_e4m3fn)
    q_scale = torch.ones(2, heads, dtype=torch.float32)
    k_scale = torch.ones(1, dtype=torch.float32)
    output, lse = adapter.attention(
        q,
        cache,
        q_descale=q_scale,
        k_descale=k_scale,
        block_table=torch.zeros(2, 1, dtype=torch.int32),
        cache_seqlens=lengths,
        cu_seqlens_q=cu,
        seqused_q=used,
        metadata=meta,
    )
    assert output.shape == (heads, 2, 512) and lse.shape == (heads, 2)
    assert operation.call_args.args[6] == 1
    assert operation.call_args.kwargs["return_softmax_lse"]


@pytest.mark.parametrize("kind", ["HISTORY", "CURRENT"])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_dcp_query_layout_is_independent_of_output_mask(runtime, kind, split, masked):
    flash = runtime.builder(size=8, heads=8).build(common([3], [2]), 1, 2, False)
    batch = flash.current if kind == "CURRENT" else flash
    q_nope, q_pe = torch.ones_like(batch.query[..., :512]), torch.full_like(batch.query[..., 512:], 2)
    if split:
        batch.query = None
    else:
        batch.query.fill_(float("nan"))
    mask = torch.tensor([False, True]) if masked else None
    batch.output_mask = mask
    batch.adapter = Mock()
    batch.adapter.attention.return_value = (q_nope.transpose(0, 1), q_nope[..., 0].T)
    impl = runtime.bind(SimpleNamespace(use_quant_flashmla=False, kv_lora_rank=512, qk_rope_head_dim=64))
    k_nope, k_pe = q_nope[:, :1], q_pe[:, :1]
    if kind == "CURRENT":
        impl._prepare_dcp_flashmla_current(flash, q_nope, q_pe, k_nope, k_pe)
    impl._run_dcp_flashmla_attention(flash, q_nope, q_pe, k_nope, k_pe, attention_kind=runtime.scope["CPKVScope"][kind])
    call = batch.adapter.attention.call_args
    query = call.args[0]
    if split:
        assert isinstance(query, tuple) and query[0] is q_nope and query[1] is q_pe
    else:
        assert query is batch.query
        torch.testing.assert_close(query, torch.cat((q_nope, q_pe), dim=-1))
    assert call.kwargs.get("output_mask") is mask


def test_split_current_allocates_component_pages_without_fused_query(runtime):
    adapter = Mock()
    prepared = adapter.for_capacity.return_value
    prepared.allocate_cache.return_value = (torch.empty(5, 128, 1, 512), torch.empty(5, 128, 1, 64))
    current = runtime.api.FlashMLACurrent.allocate_split(adapter, 129, 3, 2, torch.device("cpu"))
    adapter.for_capacity.assert_called_once_with(2, 129)
    prepared.allocate_cache.assert_called_once_with(5, device=torch.device("cpu"))
    assert current.query is None and current.schedule is None
    assert current.cache is prepared.allocate_cache.return_value
    assert current.block_table.shape == (3, 2)
    assert current.slots.tolist() == [-1] * 129
    assert current.output_mask.shape == (129,) and current.output_mask.dtype == torch.bool


def test_split_current_and_history_masks_refresh_independently(runtime, monkeypatch):
    builder = runtime.builder(size=8, rank=1, heads=8)
    allocate = builder._allocate

    def allocate_split(tokens, rows, columns, causal):
        batch = allocate(tokens, rows, columns, causal)
        # Supply the split buffer contract without installing an attention provider.
        batch.query = None
        batch.output_mask = torch.empty(tokens, dtype=torch.bool)
        batch.current.output_mask = torch.empty(tokens, dtype=torch.bool)
        batch.current.schedule = None
        return batch

    monkeypatch.setattr(builder, "_allocate", allocate_split)
    batch = builder.build(common([1, 5], [1, 1], tokens=3), 2, 2, False, retain_for_graph=True)
    assert batch.output_mask.tolist() == [True, False, True]
    assert batch.current.output_mask.tolist() == [False, False, True]
    assert batch.current.slots.tolist() == [0, 128, -1]
    schedule = batch.current.schedule
    replay = builder.build(common([5, 0], [1, 1], tokens=3), 2, 2, False)
    assert replay is batch and replay.current.schedule is schedule
    assert replay.output_mask.tolist() == [False, True, True]
    assert replay.current.output_mask.tolist() == [False, True, True]
    assert replay.current.slots.tolist() == [0, -1, -1]


@pytest.mark.parametrize("provider", ["a5", "a3"])
@pytest.mark.parametrize("interleave", [1, 4, 128])
def test_windowed_dcp_forward_matches_global_dense_reference(runtime, monkeypatch, interleave, provider):
    torch.manual_seed(97)
    size, local_heads, window = 8, 8, 1024
    queries, histories = [3, 2, 1], [1028, 129, 0]
    lengths = [history + query for history, query in zip(histories, queries)]
    tokens = sum(queries)
    keys = [torch.randn(length, 576, dtype=torch.float16) * 0.2 for length in lengths]
    query = torch.randn(tokens, size * local_heads, 576, dtype=torch.float16) * 0.2
    positions = torch.cat([torch.arange(history, history + count) for history, count in zip(histories, queries)])
    current_kv = torch.cat([sequence[-count:] for sequence, count in zip(keys, queries)])[:, None]
    if provider == "a3":
        a3 = sys.modules["vllm_ascend.attention.a3_mla_sink"]
        monkeypatch.setattr(a3.A3MLAAdapter, "_check_lengths", lambda self, lengths, cu, used: lengths.numel())

        def a3_metadata(*args, **kwargs):
            return torch.cat((args[6], kwargs["cu_seqlens_q"])).to(torch.uint8)

        def a3_attention(q_rope, rope_cache, content_cache, **kwargs):
            cu = kwargs["cu_seqlens_q"]
            mask_mode = 4 if "window_size" in kwargs else 3 if kwargs["causal"] else 0
            kind = "current" if mask_mode in (3, 4) else "history"
            runtime.events.append((kind, runtime.active_stream[0]))
            output, lse = paged_attention(
                torch.cat((kwargs["qv"], q_rope), dim=-1),
                torch.cat((content_cache, rope_cache), dim=-1),
                block_table=kwargs["page_table"],
                cache_seqlens=kwargs["cache_seqlens"],
                cu_seqlens_q=cu,
                seqused_q=cu.diff(),
                mask_mode=mask_mode,
                win_left=kwargs.get("window_size", (0, 0))[0],
                softmax_scale=kwargs["softmax_scale"],
            )
            return output.transpose(0, 1).contiguous(), lse, None, None

    history_partials = []
    scratch_partials = []
    states = []
    for rank in range(size):
        provider_op = Mock(side_effect=a3_attention) if provider == "a3" else None
        a3_adapter = (
            a3.A3MLAAdapter(
                a3.A3MLAConfig(local_heads, 0.125, mask_mode=4, sliding_window=window, dtype=torch.float16),
                provider_op,
                a3_metadata,
            )
            if provider == "a3"
            else None
        )
        builder = runtime.builder(
            size=size,
            rank=rank,
            interleave=interleave,
            heads=local_heads,
            dtype=torch.float16,
            sliding_window=window,
            query_capacity=4,
            a3_adapter=a3_adapter,
        )
        inputs = common(lengths, queries, tokens=tokens)
        inputs.positions = positions
        inputs.block_table_tensor = torch.tensor([[1, 3, 5], [2, 4, 6], [7, 8, 9]], dtype=torch.int32)
        flash = builder.build(inputs, 3, tokens, False)
        if provider == "a3":
            cache = a3_adapter.allocate_cache(10, device="cpu")
            backing = cache
        else:
            stride = 128 * 576 + 32
            backing = torch.full((10 * stride + 64,), 17.0, dtype=torch.float16)
            cache = backing.as_strided((10, 128, 1, 576), (stride, 576, 576, 1), 32)
        for request, sequence in enumerate(keys):
            owners = torch.arange(sequence.shape[0]) // interleave % size
            local = sequence[owners == rank]
            for index, row in enumerate(local):
                block = int(inputs.block_table_tensor[request, index // 128])
                if provider == "a3":
                    cache[0][block, index % 128, 0].copy_(row[:512])
                    cache[1][block, index % 128, 0].copy_(row[512:])
                else:
                    cache[block, index % 128, 0].copy_(row)
        impl = runtime.bind(
            SimpleNamespace(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                num_kv_heads=1,
                num_heads=local_heads,
                use_quant_flashmla=False,
                use_a3_mla_sink=provider == "a3",
                dcp_size=size,
                dcp_rank=rank,
                dcp_group=SimpleNamespace(unique_name="cpu-dcp"),
                _v_up_proj_batch_major=lambda latent: latent,
            )
        )
        owned = slice(rank * local_heads, (rank + 1) * local_heads)
        impl._prepare_dcp_flashmla_window(
            flash,
            query[..., :512],
            query[..., 512:],
            current_kv[..., :512],
            current_kv[..., 512:],
            cache,
        )
        snapshot = tuple(component.clone() for component in backing) if provider == "a3" else backing.clone()
        for request, (sequence, history, count) in enumerate(zip(keys, histories, queries)):
            for offset in range(count):
                token = sum(queries[:request]) + offset
                position = history + offset
                start = max(0, position - window + 1)
                local_start = int(
                    local_lengths(
                        torch.tensor(start),
                        dcp_size=size,
                        dcp_rank=rank,
                        cp_kv_cache_interleave_size=interleave,
                    )
                )
                first_full = (local_start + 127) // 128 * 128
                global_history = torch.arange(start, history)
                owners = global_history // interleave % size
                local_indices = (
                    local_lengths(
                        global_history + 1,
                        dcp_size=size,
                        dcp_rank=rank,
                        cp_kv_cache_interleave_size=interleave,
                    )
                    - 1
                )
                boundary = sequence[global_history[(owners == rank) & (local_indices < first_full)]]
                scratch_parts = [boundary]
                if rank == 0:
                    scratch_parts.append(sequence[history : position + 1])
                scratch_expected = torch.cat(scratch_parts)
                scratch_length = int(flash.current.cache_lens[token])
                rows = torch.arange(scratch_length)
                scratch_cache = torch.cat(flash.current.cache, dim=-1) if provider == "a3" else flash.current.cache
                scratch_actual = scratch_cache[flash.current.block_table[token, rows // 128], rows % 128, 0]
                torch.testing.assert_close(scratch_actual, scratch_expected)
                full_expected = sequence[global_history[(owners == rank) & (local_indices >= first_full)]]
                full_rows = torch.arange(int(flash.cache_lens[token]))
                history_cache = torch.cat(cache, dim=-1) if provider == "a3" else cache
                full_actual = history_cache[flash.block_table[token, full_rows // 128], full_rows % 128, 0]
                torch.testing.assert_close(full_actual, full_expected)
        attention_query = query
        history_kwargs = {}
        current_kwargs = {}
        if provider == "a3":
            attention_query = (query[..., :512], query[..., 512:])
            history_kwargs = {"output_mask": flash.output_mask, "normalize_output": False}
            current_kwargs = {"output_mask": flash.current.output_mask, "normalize_output": False}
        else:
            flash.query.copy_(query)
        history_partials.append(
            flash.adapter.attention(
                attention_query,
                cache,
                block_table=flash.block_table,
                cache_seqlens=flash.cache_lens,
                cu_seqlens_q=flash.cu,
                seqused_q=flash.used_q,
                metadata=flash.schedule,
                attn_mask=None,
                **history_kwargs,
            )
        )
        scratch_partials.append(
            flash.current.adapter.attention(
                attention_query if provider == "a3" else flash.current.query,
                flash.current.cache,
                block_table=flash.current.block_table,
                cache_seqlens=flash.current.cache_lens,
                cu_seqlens_q=flash.current.cu,
                seqused_q=flash.current.used_q,
                metadata=flash.current.schedule,
                attn_mask=flash.current.attn_mask,
                **current_kwargs,
            )
        )
        states.append((builder, inputs, flash, cache, backing, snapshot, impl, owned, provider_op))

    combined_partials = []
    for (history_output, history_lse), (scratch_output, scratch_lse) in zip(history_partials, scratch_partials):
        combined = combine_outputs(
            (
                [history_output.transpose(0, 1).float()],
                [history_lse.transpose(0, 1).unsqueeze(-1)],
            ),
            512,
            scatter_dim=1,
            return_lse=True,
            local_output=scratch_output.transpose(0, 1),
            local_lse=scratch_lse.transpose(0, 1).unsqueeze(-1),
        )
        combined[..., :512] = combined[..., :512].to(history_output.dtype)
        combined_partials.append(combined)

    expected = torch.zeros(tokens, size * local_heads, 512, dtype=torch.float64)
    for request, (sequence, history, count) in enumerate(zip(keys, histories, queries)):
        request_start = sum(queries[:request])
        for offset in range(count):
            token = request_start + offset
            position = history + offset
            start = max(0, position - window + 1)
            visible = sequence[start : position + 1].double()
            scores = query[token].double() @ visible.T * 0.125
            expected[token] = scores.softmax(-1) @ visible[:, :512]

    for rank, (builder, inputs, flash, cache, backing, snapshot, impl, owned, provider_op) in enumerate(states):

        def exchange(output, lse, world_size, scatter_dim, group, *, defer_combine, rank=rank, owned=owned, **kwargs):
            assert (world_size, scatter_dim, group, defer_combine) == (size, 1, "cpu-dcp", True)
            expected_partial = combined_partials[rank]
            torch.testing.assert_close(output, expected_partial[..., :512].to(output.dtype))
            torch.testing.assert_close(lse, expected_partial[..., 512:])
            return (
                [partial[:, owned, :512].to(output.dtype) for partial in combined_partials],
                [partial[:, owned, 512:] for partial in combined_partials],
            )

        monkeypatch.setattr(torch.ops.vllm, "dcp_a2a_fused", exchange, raising=False)

        def combine(
            recv,
            head_dim,
            *,
            scatter_dim,
            return_lse=False,
            local_output=None,
            local_lse=None,
            rank=rank,
            **kwargs,
        ):
            if return_lse:
                history_output, history_lse = history_partials[rank]
                scratch_output, scratch_lse = scratch_partials[rank]
                assert recv.shape == (1, tokens, size * local_heads, 513)
                assert recv.dtype == torch.float32 and recv.is_contiguous()
                torch.testing.assert_close(recv[0, ..., :512], history_output.transpose(0, 1).float())
                torch.testing.assert_close(recv[0, ..., 512:], history_lse.transpose(0, 1).unsqueeze(-1))
                torch.testing.assert_close(local_output, scratch_output.transpose(0, 1))
                torch.testing.assert_close(local_lse, scratch_lse.transpose(0, 1).unsqueeze(-1))
            else:
                assert local_output is None and local_lse is None
            return combine_outputs(
                recv,
                head_dim,
                scatter_dim=scatter_dim,
                return_lse=return_lse,
                local_output=local_output,
                local_lse=local_lse,
                **kwargs,
            )

        runtime.scope["fused_dcp_lse_combine"] = combine
        preprocessed = SimpleNamespace(
            ql_nope=query[..., :512],
            q_pe=query[..., 512:],
            dequant_scale_q_nope=None,
            current_k_nope=current_kv[..., :512],
            current_k_pe=current_kv[..., 512:],
        )
        runtime.events.clear()
        result = runtime.forward(impl, preprocessed, cache, SimpleNamespace(external_flashmla=flash, decode=None))
        torch.testing.assert_close(result[:tokens].double(), expected[:, owned], atol=8e-4, rtol=0.02)
        if provider == "a3":
            for component, original in zip(backing, snapshot):
                torch.testing.assert_close(component, original, rtol=0, atol=0, equal_nan=True)
            assert provider_op.call_count == 4
        else:
            assert torch.equal(backing, snapshot)
            assert runtime.attention_op.call_count >= 2
        assert flash.current.adapter.config.mask_mode == 4
        assert flash.adapter.config.mask_mode == 0
        events = runtime.events
        pack = events.index(("history_pack", "main"))
        wait = events.index(("wait", "main", "attn"))
        current = events.index(("current", "attn"))
        assert current < pack < wait


@pytest.mark.parametrize("provider", ["a5", "a3"])
def test_windowed_dcp_replay_refreshes_lengths_without_host_reads(runtime, monkeypatch, provider):
    a3_adapter = None
    if provider == "a3":
        a3 = sys.modules["vllm_ascend.attention.a3_mla_sink"]
        monkeypatch.setattr(a3.A3MLAAdapter, "_check_lengths", lambda self, lengths, cu, used: lengths.numel())

        def metadata(*args, **kwargs):
            return torch.cat((args[6], kwargs["cu_seqlens_q"])).to(torch.uint8)

        a3_adapter = a3.A3MLAAdapter(
            a3.A3MLAConfig(8, 0.125, mask_mode=4, sliding_window=1024, dtype=torch.float16), None, metadata
        )
    builder = runtime.builder(
        size=8, rank=3, interleave=4, heads=8, sliding_window=1024, query_capacity=4, a3_adapter=a3_adapter
    )
    inputs = common([1034], [4], tokens=8)
    inputs.positions = torch.arange(1030, 1034)
    flash = builder.build(inputs, 1, 4, False, retain_for_graph=True)
    pointers = addresses(flash)
    assert flash.cache_lens.shape[0] == 8
    assert flash.current.cache_lens.shape[0] == 8
    assert flash.token_live.tolist() == [True] * 4 + [False] * 4
    assert not flash.token_live[4:].any() and not flash.cache_lens[4:].any()
    assert not flash.current.cache_lens[4:].any()

    replay_inputs = common([1032], [2], tokens=8)
    replay_inputs.positions = torch.arange(1030, 1032)

    def forbidden(*args, **kwargs):
        pytest.fail("window metadata refresh must stay on device")

    with monkeypatch.context() as patch:
        for method in ("item", "tolist", "cpu", "numpy", "__bool__"):
            patch.setattr(torch.Tensor, method, forbidden)
        replay = builder.build(replay_inputs, 1, 2, False)
    assert replay is flash and addresses(replay) == pointers
    assert replay.token_live.tolist() == [True, True] + [False] * 6
    assert replay.used_q.tolist() == [1, 1] + [0] * 6
    assert replay.current.used_q.tolist() == replay.used_q.tolist()
    assert replay.slots.tolist() == [-1] * 8
    if provider == "a3":
        assert replay.output_mask.tolist() == (replay.cache_lens <= 0).tolist()
        assert replay.current.output_mask.tolist() == (replay.current.cache_lens <= 0).tolist()

    with builder.limit_query_positions(torch.tensor([1030]), 1031):
        clipped = builder.build(inputs, 1, 4, False)
    assert clipped.token_live.tolist() == [True] + [False] * 7
    assert clipped.current.cache_lens[1:].sum() == 0
    recovered = builder.build(inputs, 1, 4, False)
    assert recovered.token_live.tolist() == [True] * 4 + [False] * 4
