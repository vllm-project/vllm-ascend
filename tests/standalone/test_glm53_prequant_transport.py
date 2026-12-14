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
from itertools import product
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


def oracle(item, destination, domains=2):
    ids = item.topk_ids
    experts_per_domain = 256 // domains
    first_expert = destination * experts_per_domain
    owned = item.routing.mc2_mask[:, None] & (ids >= first_expert) & (ids < first_expert + experts_per_domain)
    local_ids = torch.where(owned, ids - first_expert, experts_per_domain).int()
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


@pytest.mark.parametrize(
    "rows,rank,domains",
    [*product((1, 6, 12, 24, 48, 72, 96), range(8), (2,)), *product((1, 12, 96), (0, 5, 10, 15), (4,))],
)
@pytest.mark.parametrize("case", ["mixed", "padding", "domain0_only", "inactive"])
def test_production_packets_dispatch_and_bf16_return(monkeypatch, rows, rank, domains, case):
    transport = load_transport()
    domain, lane = divmod(rank, 4)
    sources = [make_item(rows, lane + 4 * index, case) for index in range(domains)]
    item = sources[domain]
    peers = [index for index in range(domains) if index != domain]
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
        assert input_split_sizes == output_split_sizes == [0 if i == domain else rows for i in range(domains)]
        assert send.shape == recv.shape == ((domains - 1) * rows, 832)
        assert torch.equal(send, torch.cat([oracle(item, peer, domains)[4] for peer in peers]))
        recv.copy_(torch.cat([oracle(sources[peer], domain, domains)[4] for peer in peers]))

    def options(experts, capacity):
        assert experts == 256 // domains and capacity == 4 * domains * rows
        return dict(ep_world_size=4, ep_rank_id=lane, global_bs=capacity, group_ep="island")

    def dispatch(**kwargs):
        assert kwargs["quant_mode"] == 0
        assert kwargs["x_dtype"] is kwargs["y_dtype"] is FP4
        assert kwargs["scales_dtype"] is kwargs["scales"].dtype is torch.float8_e8m0fnu
        assert kwargs["expert_token_nums_type"] == 0 and kwargs["zero_expert_num"] == 1
        assert kwargs["x_active_mask"] is None
        expected = [oracle(source, domain, domains) for source in sources]
        for name, index in (("x", 0), ("scales", 1), ("expert_ids", 2)):
            actual = kwargs[name].view(torch.uint8) if name == "scales" else kwargs[name]
            assert torch.equal(actual, torch.cat([entry[index] for entry in expected]))
        observed["ids"] = kwargs["expert_ids"]
        observed["weights"] = torch.cat([entry[3] for entry in expected])
        return kwargs["x"], kwargs["scales"], "assist", "counts", "ep", "tp", "expanded"

    partial = (torch.arange(domains * rows).reshape(-1, 1).expand(-1, 6144) % 17).to(torch.bfloat16)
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
        output.copy_((contributions + other).chunk(domains)[domain])

    npu.npu_dynamic_mx_quant = quantize
    npu.npu_moe_distribute_dispatch_v2 = dispatch
    npu.npu_moe_distribute_combine_v2 = combine
    transport["dist"].all_to_all_single = exchange
    transport["dist"].reduce_scatter_tensor = reduce_scatter
    worker = dispatcher["DomainEPTokenDispatcher"]()
    worker._domain_groups = SimpleNamespace(
        ep_size=4 * domains, domains=domains, domain=domain, lane=lane, link="lane", mc2_options=options
    )
    worker.global_bs = 4 * domains * rows
    result = worker.token_dispatch(item)
    assert observed["quant_calls"] == 1
    assert result.group_list == "counts" and result.group_list_type == 0
    assert isinstance(result.combine_metadata, dispatcher["PrequantizedDomainEPCombineMetadata"])
    worker._prequantized_ep8 = False
    assert torch.equal(worker.token_combine(partial, result.combine_metadata), (partial + other).chunk(domains)[domain])
    assert all(
        torch.equal(before, after)
        for before, after in zip(
            saved, (item.hidden_states, item.topk_ids, item.topk_weights, item.routing.mc2_mask), strict=True
        )
    )
    with pytest.raises(ValueError, match="unbiased"):
        worker.token_combine(partial, result.combine_metadata, bias=torch.zeros(1))


@pytest.mark.parametrize("condition", ["disabled", "counts", "fp8", "no_y_dtype", "redundant", "float32", "large"])
def test_ineligible_dispatch_preserves_original_paths(condition):
    transport = load_transport()
    npu = SimpleNamespace(float4_e2m1fn_x2=FP4)
    scope = load_dispatcher(transport, npu, SimpleNamespace(enable_glm53_ep8_prequantized_dispatch=True))
    worker = scope["DomainEPTokenDispatcher"]()
    worker._domain_groups = SimpleNamespace(ep_size=16, domains=4)
    item = make_item(12, 0, "mixed")
    worker._prequantized_ep8 = condition != "disabled"
    item.quant.count_type = int(condition == "counts")
    item.routing.global_redundant_expert_num = int(condition == "redundant")
    if condition == "fp8":
        item.quant.dtype = torch.float8_e4m3fn
    if condition == "no_y_dtype":
        item.quant.dtype = None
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


def test_remote_packet_writes_every_router_slot_and_padding():
    transport = load_transport()
    rows, width, topk, experts = 2, 128, 3, 256
    groups = SimpleNamespace(ep_size=16, domains=4, domain=1, lane=0)
    instance = transport["EPDomainTransport"](groups, rows, width, topk, experts, "cpu")
    instance.send.fill_(-12345)
    item = make_item(rows, 0, "mixed")
    item.hidden_states = item.hidden_states[:, :width]
    item.topk_ids = torch.tensor([[0, 127, 192], [170, 193, 200]])
    item.topk_weights = torch.tensor([[0.5, 0.25, 0.125], [0.75, 0.875, 0.625]])
    q, scales = payload(item.hidden_states)
    transport["pack_domains"][rows, groups.domains](
        q.contiguous().view(torch.int32),
        scales.contiguous().view(torch.int32),
        item.topk_ids.int(),
        item.topk_weights,
        item.routing.mc2_mask,
        instance.send,
        instance.joined.view(torch.int32),
        instance.scales.view(torch.int32),
        instance.ids,
        instance.weights,
        rows,
        width // 8,
        width // 128,
        topk,
        instance.stride,
        experts // 4,
        groups.domain,
        16,
        1,
        4,
        1,
    )
    packets = torch.cat([oracle(item, peer, 4)[4] for peer in (0, 2, 3)])
    expected = torch.nn.functional.pad(packets, (0, 1))
    assert torch.equal(instance.send, expected)


@pytest.mark.parametrize(
    "devices,valid",
    [
        (list(range(8)), True),
        (list(range(8, 16)) + list(range(8)), True),
        ([1, 2, 3, 4, 8, 9, 10, 11], False),
        ([0, 1, 4, 5, 2, 3, 6, 7], False),
        ([0, 1, 2, 3] * 2, False),
        ([0, 1, 2, -1, 4, 5, 6, 7], False),
    ],
)
def test_worker_checks_physical_devices_across_engine_boundaries(devices, valid):
    path = OPS / "ep16_dispatcher.py"
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if getattr(node, "name", "") == "_check_prequantized_domain_devices"
    ]
    ep = SimpleNamespace(ranks=list(range(len(devices))), cpu_group="ep-cpu")

    def gather(output, physical_id, group):
        assert group is ep.cpu_group
        assert physical_id.device.type == "cpu"
        for tensor, device in zip(output, devices, strict=True):
            tensor.fill_(device)

    scope = dict(
        DOMAIN_SIZE=4,
        get_ep_group=lambda: ep,
        torch=torch,
        torch_npu=SimpleNamespace(npu=SimpleNamespace(current_device=lambda: 0)),
        current_platform=SimpleNamespace(visible_device_id_to_physical_device_id=lambda _: devices[0]),
        dist=SimpleNamespace(all_gather=gather),
    )
    execute_nodes(nodes, path, scope)
    if valid:
        scope["_check_prequantized_domain_devices"]()
    else:
        with pytest.raises(RuntimeError, match="physical"):
            scope["_check_prequantized_domain_devices"]()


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
