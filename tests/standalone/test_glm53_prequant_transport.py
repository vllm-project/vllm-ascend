# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Execute production packet bodies on CPU; native quantization/MC2 are mocked.

The byte oracle is independent of the Triton kernels. These tests validate
transport and operator contracts, not NPU arithmetic, graph replay or speed.
"""

import __future__

import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "vllm_ascend/ops/fused_moe"
FP4 = object()
torch.set_num_threads(1)


class DeviceValue(np.ndarray):
    def to(self, dtype, bitcast=False):
        result = self.view(dtype) if bitcast else self.astype(dtype)
        return result.view(DeviceValue)


def value(data):
    return np.asarray(data).view(DeviceValue)


class Pointer:
    def __init__(self, tensor, offset=0):
        self.array = tensor.detach().numpy().reshape(-1) if isinstance(tensor, torch.Tensor) else tensor
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.array, self.offset + offset)


class CpuTritonLanguage:
    """Only the vector primitives used by the production pack/unpack kernels."""

    int1 = np.bool_
    int32 = np.int32
    float32 = np.float32
    constexpr = object()

    def program_id(self, axis):
        return self.program[axis]

    @staticmethod
    def arange(start, stop):
        return value(np.arange(start, stop))

    @staticmethod
    def load(pointer, mask=True, other=0):
        offsets, masks = np.broadcast_arrays(pointer.offset, mask)
        result = np.full(offsets.shape, other, dtype=pointer.array.dtype)
        result[masks] = pointer.array[offsets[masks]]
        return value(result)

    @staticmethod
    def store(pointer, data, mask=True):
        offsets, data, masks = np.broadcast_arrays(pointer.offset, data, mask)
        pointer.array[offsets[masks]] = data[masks]

    @staticmethod
    def where(condition, yes, no):
        return value(np.where(condition, yes, no))

    @staticmethod
    def sum(data, axis):
        return value(np.sum(data, axis=axis))


class CpuKernel:
    def __init__(self, function, language):
        self.function = function
        self.language = language

    def __getitem__(self, grid):
        def launch(*args):
            args = [Pointer(arg) if isinstance(arg, torch.Tensor) else arg for arg in args]
            for program in np.ndindex(*grid):
                self.language.program = program
                self.function(*args)

        return launch


def execute_nodes(nodes, path, scope):
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec", flags=__future__.annotations.compiler_flag),
        scope,
    )


def load_transport():
    path = OPS / "ep8_prequant_transport.py"
    assert path.exists(), "source-prequantized EP8 transport is missing"
    language = CpuTritonLanguage()
    scope = dict(
        torch=torch,
        tl=language,
        dist=SimpleNamespace(),
        triton=SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    )
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.Assign, ast.ClassDef, ast.FunctionDef))]
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []
    execute_nodes(nodes, path, scope)
    for name in ("pack_domains", "unpack_domains"):
        scope[name] = CpuKernel(scope[name], language)
    return scope


@dataclass(frozen=True, slots=True)
class CombineMetadata:
    topk_ids: object
    topk_weights: object
    expert_map: object
    ep_recv_counts: object
    tp_recv_counts: object
    assist_info_for_combine: object
    expand_scales: object
    quant: object
    mc2_mask: object = None


class BaseDispatcher:
    global_bs = 0

    def get_dispatch_mc2_kwargs(self, item):
        return dict(
            moe_expert_num=256,
            quant_mode=item.quant.mode,
            y_dtype=item.quant.dtype,
            expert_token_nums_type=item.quant.count_type,
        )

    def token_dispatch(self, item):
        return "flat"

    def token_combine(self, hidden, metadata, bias=None):
        return "flat-return"


def load_dispatcher(transport, npu, enabled):
    path = OPS / "ep16_dispatcher.py"
    names = {"DomainEPCombineMetadata", "PrequantizedDomainEPCombineMetadata", "DomainEPTokenDispatcher"}
    nodes = [node for node in ast.parse(path.read_text()).body if getattr(node, "name", "") in names]
    assert {node.name for node in nodes} == names, "prequantized dispatcher and combine metadata are missing"
    scope = dict(
        torch=torch,
        torch_npu=npu,
        dataclass=dataclass,
        field=field,
        EPDomainTransport=transport["EPDomainTransport"],
        DomainTransport=object,
        DomainGroups=SimpleNamespace,
        DOMAIN_SIZE=4,
        MAX_DOMAIN_EP_LOCAL_ROWS=96,
        MAX_DOMAIN_EP_TOPK=16,
        MoEMC2CombineMetadata=CombineMetadata,
        MoETokenDispatchInput=SimpleNamespace,
        MoETokenDispatchOutput=SimpleNamespace,
        TokenDispatcherWithMC2=BaseDispatcher,
        get_ascend_config=lambda: enabled,
        check_domain_layout=lambda: None,
        logger=SimpleNamespace(info=lambda *args: None),
    )
    shape = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", "") == "PREQUANTIZED_GLM53_SHAPE" for target in node.targets)
    ]
    execute_nodes(shape, path, scope)
    execute_nodes(nodes, path, scope)
    return scope


def payload(x):
    rows, width = x.shape
    row_codes = x[:, 0].to(torch.int64)[:, None]
    q = ((torch.arange(width // 2)[None, :] * 19 + row_codes * 7) % 256).to(torch.uint8)
    scales = ((torch.arange(width // 32)[None, :] * 23 + row_codes * 11) % 256).to(torch.uint8)
    return q, scales


def make_item(rows, rank, case):
    width, topk = 6144, 8
    row = torch.arange(rows)
    ids = (row[:, None] * 13 + torch.arange(topk)[None, :] * 31 + rank * 7) % 256
    ids[0] = torch.tensor([-1, 0, 31, 127, 128, 224, 255, 256])
    if case == "domain0_only":
        ids %= 128
    active = row < (max(0, rows - rank) if case == "padding" else rows)
    if case == "inactive":
        active[:] = False
    x = (row[:, None] + 16 * rank).to(torch.bfloat16).expand(-1, width).clone()
    return SimpleNamespace(
        hidden_states=x,
        topk_ids=ids,
        topk_weights=((ids % 11) + 1).float() / 64,
        routing=SimpleNamespace(expert_map=torch.arange(256), global_redundant_expert_num=0, mc2_mask=active),
        quant=SimpleNamespace(mode=4, dtype=FP4, count_type=0),
    )


def oracle(item, destination):
    ids = item.topk_ids
    owned = item.routing.mc2_mask[:, None] & (ids >= destination * 128) & (ids < (destination + 1) * 128)
    local_ids = torch.where(owned, ids - destination * 128, 128).int()
    weights = torch.where(owned, item.topk_weights, 0)
    has_route = owned.any(dim=1)
    q, scales = payload(item.hidden_states)
    q = torch.where(has_route[:, None], q, 0)
    scales = torch.where(has_route[:, None], scales, 0)
    packet = torch.cat(
        (
            q.contiguous().view(torch.int32),
            scales.contiguous().view(torch.int32),
            local_ids,
            weights.contiguous().view(torch.int32),
        ),
        dim=1,
    )
    return q, scales, local_ids, weights, packet


@pytest.mark.parametrize("rows", [1, 6, 12, 24, 48, 72, 96])
@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("case", ["mixed", "padding", "domain0_only", "inactive"])
def test_production_packets_dispatch_and_bf16_return(monkeypatch, rows, rank, case):
    transport = load_transport()
    domain, lane = divmod(rank, 4)
    pair = [make_item(rows, lane, case), make_item(rows, lane + 4, case)]
    item, peer = pair[domain], pair[1 - domain]
    saved = [tensor.clone() for tensor in (item.hidden_states, item.topk_ids, item.topk_weights, item.routing.mc2_mask)]
    npu = SimpleNamespace(float4_e2m1fn_x2=FP4, float8_e8m0fnu=torch.float8_e8m0fnu)
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    enabled = SimpleNamespace(enable_glm53_ep8_prequantized_dispatch=True)
    dispatcher = load_dispatcher(transport, npu, enabled)
    observed = {}

    def quantize(x, *, dst_type, round_mode):
        assert dst_type is FP4 and round_mode == "round"
        observed["quant_calls"] = observed.get("quant_calls", 0) + 1
        q, scales = payload(x)
        return q, scales.reshape(rows, 96, 2)

    def exchange(recv, send, output_split_sizes, input_split_sizes, group):
        assert group == "lane"
        assert input_split_sizes == output_split_sizes == ([0, rows] if domain == 0 else [rows, 0])
        assert send.shape == recv.shape == (rows, 832)
        assert torch.equal(send, oracle(item, 1 - domain)[4])
        recv.copy_(oracle(peer, domain)[4])

    def options(experts, capacity):
        assert experts == 128 and capacity == 8 * rows
        return dict(ep_world_size=4, ep_rank_id=lane, global_bs=capacity, group_ep="island")

    def dispatch(**kwargs):
        assert kwargs["quant_mode"] == 0
        assert kwargs["x_dtype"] is kwargs["y_dtype"] is FP4
        assert kwargs["scales_dtype"] is kwargs["scales"].dtype is torch.float8_e8m0fnu
        assert kwargs["expert_token_nums_type"] == 0 and kwargs["zero_expert_num"] == 1
        assert kwargs["x_active_mask"] is None
        expected = [oracle(source, domain) for source in pair]
        for name, index in (("x", 0), ("scales", 1), ("expert_ids", 2)):
            actual = kwargs[name].view(torch.uint8) if name == "scales" else kwargs[name]
            assert torch.equal(actual, torch.cat([entry[index] for entry in expected]))
        observed["ids"] = kwargs["expert_ids"]
        observed["weights"] = torch.cat([entry[3] for entry in expected])
        return kwargs["x"], kwargs["scales"], "assist", "counts", "ep", "tp", "expanded"

    partial = (torch.arange(2 * rows).reshape(-1, 1).expand(-1, 6144) % 17).to(torch.bfloat16)
    other = (partial + 3).to(torch.bfloat16)

    def combine(**kwargs):
        assert kwargs["comm_quant_mode"] == 0 and kwargs["zero_expert_num"] == 1
        assert kwargs["x_active_mask"] is None and kwargs["expert_ids"] is observed["ids"]
        assert torch.equal(kwargs["expert_scales"], observed["weights"])
        assert [
            kwargs[key] for key in ("assist_info_for_combine", "ep_send_counts", "tp_send_counts", "expand_scales")
        ] == ["assist", "ep", "tp", "expanded"]
        return kwargs["expand_x"]

    def reduce_scatter(output, contributions, group):
        assert group == "lane" and contributions.dtype == torch.bfloat16
        assert torch.equal(contributions, partial)
        output.copy_((contributions + other).chunk(2)[domain])

    npu.npu_dynamic_mx_quant = quantize
    npu.npu_moe_distribute_dispatch_v2 = dispatch
    npu.npu_moe_distribute_combine_v2 = combine
    transport["dist"].all_to_all_single = exchange
    transport["dist"].reduce_scatter_tensor = reduce_scatter
    worker = dispatcher["DomainEPTokenDispatcher"]()
    worker._domain_groups = SimpleNamespace(
        ep_size=8, domains=2, domain=domain, lane=lane, link="lane", mc2_options=options
    )
    result = worker.token_dispatch(item)
    assert observed["quant_calls"] == 1
    assert result.group_list == "counts" and result.group_list_type == 0
    assert isinstance(result.combine_metadata, dispatcher["PrequantizedDomainEPCombineMetadata"])
    worker._prequantized_ep8 = False
    assert torch.equal(worker.token_combine(partial, result.combine_metadata), (partial + other).chunk(2)[domain])
    assert all(
        torch.equal(before, after)
        for before, after in zip(
            saved, (item.hidden_states, item.topk_ids, item.topk_weights, item.routing.mc2_mask), strict=True
        )
    )
    with pytest.raises(ValueError, match="unbiased"):
        worker.token_combine(partial, result.combine_metadata, bias=torch.zeros(1))


@pytest.mark.parametrize("condition", ["disabled", "counts", "ep16", "redundant", "float32", "large"])
def test_ineligible_dispatch_preserves_original_paths(monkeypatch, condition):
    transport = load_transport()
    npu = SimpleNamespace(float4_e2m1fn_x2=FP4)
    scope = load_dispatcher(transport, npu, SimpleNamespace(enable_glm53_ep8_prequantized_dispatch=True))
    worker = scope["DomainEPTokenDispatcher"]()
    worker._domain_groups = SimpleNamespace(
        ep_size=16 if condition == "ep16" else 8, domains=4 if condition == "ep16" else 2
    )
    item = make_item(12, 0, "mixed")
    worker._prequantized_ep8 = condition != "disabled"
    item.quant.count_type = int(condition == "counts")
    item.routing.global_redundant_expert_num = int(condition == "redundant")
    if condition == "float32":
        item.hidden_states = item.hidden_states.float()
    if condition == "large":
        item.hidden_states = torch.empty((97, 6144), dtype=torch.bfloat16)

    def bf16_transport(*args):
        raise LookupError("original BF16 domain path")

    scope["DomainTransport"] = bf16_transport
    if condition in ("redundant", "float32", "large"):
        assert worker.token_dispatch(item) == "flat"
    else:
        with pytest.raises(LookupError, match="original BF16 domain"):
            worker.token_dispatch(item)
    assert worker.token_combine(torch.empty(1), object()) == "flat-return"


@pytest.mark.parametrize(
    "rows,width,topk,experts", [(0, 6144, 8, 256), (1, 127, 8, 256), (1, 6144, 17, 256), (1, 6144, 8, 255)]
)
def test_malformed_packet_shape_fails_before_allocation(rows, width, topk, experts):
    transport = load_transport()
    with pytest.raises(ValueError):
        transport["EPDomainTransport"](
            SimpleNamespace(ep_size=8, domains=2, domain=0, lane=0), rows, width, topk, experts, "cpu"
        )


@pytest.mark.parametrize("condition", ["dtype", "width", "ids", "weights", "mask"])
def test_prepare_rejects_invalid_inputs_before_quantization(monkeypatch, condition):
    transport = load_transport()
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    instance = transport["EPDomainTransport"](
        SimpleNamespace(ep_size=8, domains=2, domain=0, lane=0), 1, 6144, 8, 256, "cpu"
    )
    item = make_item(1, 0, "mixed")
    x = item.hidden_states.float() if condition == "dtype" else item.hidden_states
    if condition == "width":
        x = x[:, :128]
    ids = item.topk_ids[:, :1] if condition == "ids" else item.topk_ids
    weights = item.topk_weights[:, :1] if condition == "weights" else item.topk_weights
    active = torch.zeros((2,), dtype=torch.bool) if condition == "mask" else item.routing.mc2_mask
    with pytest.raises(ValueError):
        instance.prepare(x, ids, weights, active)


@pytest.mark.parametrize("condition", ["dtype", "rows", "width"])
def test_finish_rejects_invalid_partials_before_collective(condition):
    transport = load_transport()
    instance = transport["EPDomainTransport"](
        SimpleNamespace(ep_size=8, domains=2, domain=0, lane=0), 1, 6144, 8, 256, "cpu"
    )
    partial = torch.zeros((2, 6144), dtype=torch.bfloat16)
    if condition == "dtype":
        partial = partial.float()
    elif condition == "rows":
        partial = partial[:1]
    else:
        partial = partial[:, :128]
    with pytest.raises(ValueError):
        instance.finish(partial)
