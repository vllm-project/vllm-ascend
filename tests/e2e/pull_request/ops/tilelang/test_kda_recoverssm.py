# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang KDA Verify and Commit accuracy, records and ACL Graph replay."""

from importlib import import_module
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker.workspace import current_workspace_manager, init_workspace_manager, reset_workspace_manager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder
from vllm_ascend.ops import kda_recoverssm
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as kda_verify
from vllm_ascend.ops.triton.kda import recoverssm

pytestmark = [
    pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950"),
    pytest.mark.skip_global_cleanup,
]

HEAD_DIM = 128
SENTINEL = -31.0
RECORD_NAMES = ("correction_cache", "kg_cache", "decay_cache", "normalized_key_cache")


def assert_accuracy(actual, expected, name):
    """Require both the mixed-tolerance pass ratio and maximum-error limit."""
    rtol, atol, limit = {
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float32: (2**-10, 2**-16, 0.01),
    }[actual.dtype]
    assert actual.shape == expected.shape
    observed, golden = (tensor.detach().to(device="cpu", dtype=torch.float64) for tensor in (actual, expected))
    error = (observed - golden).abs()
    ratio = float((error <= atol + rtol * golden.abs()).double().mean())
    maximum = float(error.max())
    assert ratio >= 0.99, f"{name}: mixed-tolerance pass ratio {ratio} < 0.99"
    assert maximum <= limit, f"{name}: maximum absolute error {maximum}, allowed {limit}"


def reference(call, starts, blocks):
    """Independent FP64 recurrence for Verify output and numerical records."""
    q, k, v, raw_g, raw_beta, a_log, bias, state = (
        call[name].detach().to(device="cpu", dtype=torch.float64)
        for name in ("q", "k", "v", "raw_g", "raw_beta", "A_log", "dt_bias", "checkpoint_state")
    )
    output, records = torch.zeros_like(v), {}
    heads, _, dim = state.shape[1:]
    for row, block in enumerate(blocks):
        if block == 0:
            continue
        current = state[block].clone()
        corrections, decays, normalized_keys = [], [], []
        for token in range(starts[row], starts[row + 1]):
            key, query = k[0, token], q[0, token]
            key_norm = torch.linalg.vector_norm(key, dim=-1, keepdim=True)
            query_norm = torch.linalg.vector_norm(query, dim=-1, keepdim=True)
            key = key / torch.where(key_norm == 0, 1.0, key_norm)
            query = query / torch.where(query_norm == 0, 1.0, query_norm) * dim**-0.5
            gate_input = raw_g[0, token] + bias.view(heads, dim)
            a = a_log.view(heads, 1).exp()
            gate = call["lower_bound"] * torch.sigmoid(a * gate_input)
            decay = gate.exp()
            current = current * decay[:, None, :]
            correction = raw_beta[0, token].sigmoid()[:, None] * (v[0, token] - (current * key[:, None, :]).sum(-1))
            corrections.append(correction)
            decays.append(decay)
            normalized_keys.append(key)
            current = current + correction[:, :, None] * key[:, None, :]
            output[0, token] = (current * query[:, None, :]).sum(-1)
        records[block] = tuple(torch.stack(values, dim=1) for values in (corrections, decays, normalized_keys))
    return output, records


@pytest.fixture(autouse=True)
def worker_workspace():
    pytest.importorskip("tilelang.ascend")
    torch.npu.set_device(0)
    torch.manual_seed(61566)
    reset_workspace_manager()
    init_workspace_manager(torch.device("npu", 0))
    yield current_workspace_manager()
    torch.npu.synchronize()
    reset_workspace_manager()


def make_case(heads, window, batch=3, *, record_dtype=torch.bfloat16, strided_beta=False):
    """Build the packed, bounded-gate Kimi serving layout."""
    device, dim = torch.device("npu", 0), HEAD_DIM
    capacity = batch + 2
    starts = list(accumulate((window, window - 1, 1)[:batch], initial=0))
    blocks = list(range(1, batch + 1))
    indices = torch.tensor(blocks, dtype=torch.int32, device=device)[:, None].repeat(1, window)[:, 0]
    q, k, v = torch.randn(1, starts[-1], 3 * heads, dim, dtype=torch.bfloat16, device=device).split(heads, dim=2)
    q[:, 0].zero_()
    k[:, -1].zero_()
    gate = torch.randn_like(q).contiguous()
    row_stride = heads * dim * dim + dim
    storage = torch.randn(batch + 3, row_stride, device=device) * 0.05
    state = storage.as_strided((batch + 3, heads, dim, dim), (row_stride, dim * dim, dim, 1))
    shape = (capacity, heads, window, dim)
    beta = torch.randn(1, starts[-1], heads, dtype=q.dtype, device=device)
    if strided_beta:
        # Match the TP8 beta view into the fused BFG projection.
        bfg = beta.new_full((1, starts[-1], heads * (1 + 2 * dim)), float("nan"))
        beta = bfg[..., :heads].copy_(beta)
        assert not beta.is_contiguous()
    call = dict(
        q=q,
        k=k,
        v=v,
        raw_g=gate,
        raw_beta=beta,
        A_log=torch.randn(heads, device=device) * 0.1,
        dt_bias=torch.randn(heads * dim, device=device) * 0.1,
        lower_bound=-5.0,
        checkpoint_state=state,
        correction_cache=torch.full(shape, SENTINEL, device=device),
        kg_cache=torch.full((*shape[:-1], 2 * dim), SENTINEL, dtype=q.dtype, device=device),
        query_start_loc=torch.tensor(starts, dtype=torch.int32, device=device),
        state_indices=indices,
        spec_query_len=window,
        out=torch.full(v.shape, SENTINEL, dtype=q.dtype, device=device),
        decay_cache=torch.full(shape, SENTINEL, dtype=record_dtype, device=device),
        normalized_key_cache=torch.full(shape, SENTINEL, dtype=record_dtype, device=device),
    )
    # exp(-5 * sigmoid(-8.5)) is about 0.999 and rounds to one in BF16.
    call["A_log"][0] = 0
    call["dt_bias"][0] = 0
    gate[0, 0, 0, 0] = -8.5
    layer = SimpleNamespace(
        recoverssm_records=SimpleNamespace(
            correction=call["correction_cache"],
            key_gate=call["kg_cache"],
            decay_cache=call["decay_cache"],
            normalized_key_cache=call["normalized_key_cache"],
        ),
        gate_lower_bound=-5.0,
        kv_cache=(None, state),
    )
    kda_verify.prepare_kda_verify([layer])
    owner = getattr(call["correction_cache"], kda_verify.VERIFY_OWNER_ATTRIBUTE)
    return SimpleNamespace(
        call=call, layer=layer, owner=owner, starts=starts, blocks=blocks, storage=storage, original=storage.clone()
    )


def assert_result(case):
    """Validate outputs, read-only checkpoints, copied data and record bounds."""
    call, starts, blocks = case.call, case.starts, case.blocks
    torch.testing.assert_close(case.storage, case.original, rtol=0, atol=0)
    expected, records = reference(call, starts, blocks)
    assert_accuracy(call["out"], expected, "output")
    if blocks[0] > 0 and call["decay_cache"].dtype == torch.float32:
        torch.testing.assert_close(
            call["decay_cache"][0, 0, 0, 0].cpu().double(), records[blocks[0]][1][0, 0, 0], rtol=1e-5, atol=1e-6
        )
    for row, block in enumerate(blocks):
        length = starts[row + 1] - starts[row]
        if block > 0:
            for name, golden in zip(("correction_cache", "decay_cache", "normalized_key_cache"), records[block]):
                assert_accuracy(call[name][row, :, :length], golden, f"row{row}/{name}")
            span = slice(starts[row], starts[row + 1])
            kg = call["kg_cache"][row, :, :length]
            torch.testing.assert_close(kg[..., :HEAD_DIM], call["k"][0, span].transpose(0, 1), rtol=0, atol=0)
        else:
            length = 0
        for name in RECORD_NAMES:
            assert torch.all(call[name][row, :, length:] == SENTINEL)
    for name in RECORD_NAMES:
        assert torch.all(call[name][len(blocks) :] == SENTINEL)
    assert torch.all(call["kg_cache"][..., HEAD_DIM:] == SENTINEL)


def capture(cases, workspace):
    workspace.lock()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for case in cases:
            output = kda_verify.kda_recoverssm_verify(**case.call)
            assert case.call["out"] is None or output is case.call["out"]
            case.call["out"] = output
    return graph


def check_replay(graph, cases):
    for case in cases:
        for name in (*RECORD_NAMES, "out"):
            case.call[name].fill_(SENTINEL)
    graph.replay()
    torch.npu.synchronize()
    for case in cases:
        assert_result(case)


@pytest.mark.parametrize(
    "window,heads,second_batch,record_dtype",
    [
        (2, 12, 1, torch.bfloat16),
        (4, 12, 2, torch.float32),
        (4, 96, 1, torch.bfloat16),
        (8, 3, 2, torch.float32),
    ],
)
@torch.inference_mode()
def test_warmed_multilayer_graph_replay(window, heads, second_batch, record_dtype, worker_workspace, monkeypatch):
    """First capture reuses warmed kernels and scratch without mixing layers."""
    cases = [
        make_case(heads, window, record_dtype=record_dtype, strided_beta=True),
        make_case(heads, window, second_batch, record_dtype=record_dtype),
    ]
    assert cases[0].owner.kernel is None
    cases[0].call["out"] = None
    registry = JitWarmupRegistry(None)
    with registry.activate():
        kda_verify.register_kda_verify({str(i): case.layer for i, case in enumerate(cases)})
    registry.warmup()
    owner = cases[0].owner
    assert owner.kernel is cases[1].owner.kernel
    key = kda_verify.VerifyCompileKey(True, window, heads * HEAD_DIM, True, record_dtype)
    assert len(owner.kernel._compiled_cache) == 2
    executor = Mock(wraps=owner.kernel.executor)
    unexpected = Mock(side_effect=AssertionError("Capture must reuse startup executors"))
    monkeypatch.setattr(owner.kernel, "executor", executor)
    monkeypatch.setattr(owner.kernel, "compile", unexpected)
    monkeypatch.setattr(kda_verify, "_fallback_verify", unexpected)
    shared = owner._workspace()
    pointers = tuple(t.data_ptr() for t in shared)
    assert tuple(t.data_ptr() for t in cases[1].owner._workspace()) == pointers
    # No eager launch before capture may hide a missing startup key.
    graph = capture(cases, worker_workspace)
    assert cases[0].call["out"].data_ptr() == owner.output(cases[0].call["v"]).data_ptr()
    assert executor.call_args_list == [call(key)] * len(cases)
    for blocks in ([1, 2, 3], [0, 1, 2]):
        for case in cases:
            case.blocks = blocks[: len(case.starts) - 1]
            case.call["state_indices"].copy_(torch.tensor(case.blocks, dtype=torch.int32, device="npu"))
            case.call["q"].mul_(-0.5)
            case.call["v"].mul_(-1)
            case.call["raw_beta"].add_(0.125)
        for tensor in shared:
            tensor.fill_(float("nan"))
        check_replay(graph, cases)
    graph.reset()


@pytest.mark.parametrize("record_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_capture_miss_uses_real_fallback(record_dtype, worker_workspace, monkeypatch):
    case = make_case(3, 4, record_dtype=record_dtype, strided_beta=True)
    case.owner.bind(case.call["checkpoint_state"], {})
    # Compile the existing fallback before capture without an unprepared Verify call.
    kda_verify._fallback_verify(**case.call)
    fallback = Mock(wraps=kda_verify._fallback_verify)
    monkeypatch.setattr(kda_verify, "_fallback_verify", fallback)
    monkeypatch.setattr(
        case.owner.kernel, "compile", Mock(side_effect=AssertionError("Capture must not compile TileLang"))
    )
    graph = capture([case], worker_workspace)
    check_replay(graph, [case])
    fallback.assert_called_once()
    assert fallback.call_args.args[4] is case.call["raw_beta"]
    graph.reset()


@pytest.mark.parametrize("align", [False, True])
@torch.inference_mode()
def test_glm_kda_verify_and_commit_accepted_prefix(monkeypatch, align):
    device = torch.device("npu", 0)
    generator = torch.Generator().manual_seed(42)
    heads, dim, window = 16, 128, 6
    # On 32 Cube cores, 12 rows give each core three head pairs, crossing request boundaries.
    lengths = (6, 1, 4, 3, 2, 5, 6, 1, 3, 6, 2, 0)
    accepted = (2, 1, 3, 1, 2, 4, 6, 1, 2, 5, 1, 1)
    capacity = len(lengths)
    channels = 3 * heads * dim

    def sample(*shape):
        return (torch.randint(-4, 5, shape, generator=generator) / 8).bfloat16()

    history = sample(capacity + 1, window + 2, channels)
    state = sample(capacity + 1, heads, dim, dim).float() / 8
    conv = history.to(device)
    stride = (state.stride(0) + 64, *state.stride()[1:])
    checkpoint = torch.empty_strided(state.shape, stride, dtype=state.dtype, device=device).copy_(state)
    commit_dtype = torch.int64 if align else torch.int32
    weight = sample(4, channels)
    norm_weight = sample(dim)
    norm = SimpleNamespace(weight=norm_weight.to(device), eps=1e-5, activation="sigmoid", bias=None)
    layer = SimpleNamespace(
        kv_cache=(conv.transpose(1, 2) if is_conv_state_dim_first() else conv, checkpoint),
        num_spec=window - 1,
        head_dim=dim,
        local_num_heads=heads,
        pcp_size=1,
        get_state_dtype=lambda: (conv.dtype, checkpoint.dtype),
        kda_lower_bound=-5.0,
        A_log=torch.zeros(heads, dtype=torch.float32, device=device),
        dt_bias=torch.zeros(heads * dim, dtype=torch.float32, device=device),
        _merged_conv_weight=weight.to(device),
        o_norm=norm,
    )
    builder = Glm5NextRecoverSSMMetadataBuilder.__new__(Glm5NextRecoverSSMMetadataBuilder)
    builder.layer_names = ["kda"]
    builder.kv_cache_spec = SimpleNamespace(block_size=8)
    builder.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=capacity),
        model_config=SimpleNamespace(dtype=conv.dtype),
        num_speculative_tokens=window - 1,
        compilation_config=SimpleNamespace(static_forward_context={"kda": layer}),
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
        cache_config=SimpleNamespace(enable_prefix_caching=align),
    )
    builder._commit_layers = builder.recoverssm_context = None
    layer.recoverssm_records, verifier = kda_recoverssm.prepare_verify(builder.vllm_config, layer)
    records = layer.recoverssm_records
    registry = JitWarmupRegistry(None)
    with registry.activate():
        verifier.bind(layer, (conv, checkpoint), layer._merged_conv_weight)
        builder._commit = kda_recoverssm.Commit(
            builder.vllm_config, builder.layer_names, device, builder.kv_cache_spec.block_size
        )
    jit_module = import_module("tilelang.jit")
    compile_kernel = Mock(wraps=jit_module.compile)
    monkeypatch.setattr(jit_module, "compile", compile_kernel)
    registry.warmup()
    assert compile_kernel.call_count == 10
    context = builder._get_recoverssm_context()
    monkeypatch.setattr(recoverssm, "prepare_commit_plan", Mock(side_effect=AssertionError("unexpected fallback")))

    def reference(page, span, count, destination):
        raw = torch.cat((history[page, :3], x[span]))
        filtered = (raw.unfold(0, 4, 1).float() * weight.T.float()).sum(-1)
        qkv = F.silu(filtered).bfloat16().view(-1, 3, heads, dim)
        q, k, v = qkv.float().unbind(1)
        q, k = F.normalize(q, dim=-1) / dim**0.5, F.normalize(k, dim=-1)
        expected = []
        current = state[page]
        for t, token in enumerate(range(span.start, span.stop)):
            current = current * (layer.kda_lower_bound * forget[token].float().sigmoid()).exp()[:, None, :]
            correction = beta[token].float().sigmoid()[:, None] * (v[t] - (current @ k[t, :, :, None]).squeeze(-1))
            current = current + correction[:, :, None] * k[t, :, None, :]
            expected.append((current @ q[t, :, :, None]).squeeze(-1))
            if destination != page and t == 0:
                state[page].copy_(current)
                history[page, :3].copy_(raw[1:4])
            if t + 1 == count:
                state[destination].copy_(current)
        history[destination, :3].copy_(raw[count : count + 3])
        core = torch.stack(expected).bfloat16().float()
        normalized = F.rms_norm(core, (dim,), norm_weight.float(), norm.eps)
        expected_out = (normalized * gate[span].float().sigmoid()).bfloat16()
        torch.testing.assert_close(out[0, span].cpu(), expected_out, rtol=2**-6, atol=2**-6)
        return qkv

    def run_step():
        assert verifier.try_fused(x_npu, g, beta_npu[None], z, conv, checkpoint, records, starts, indices, out)
        context.commit(counts, indices.to(commit_dtype), starts.to(commit_dtype), **options)

    for widths, prefix in ((lengths, accepted), ((1,), (1,))):
        replay = len(widths) > 1
        untouched = [0] if align and replay else [0, capacity]
        untouched_before = checkpoint.cpu()[untouched]
        offsets = list(accumulate(widths, initial=0))
        pages = [*range(capacity - 1, 0, -1), 0] if replay else [1]
        tokens = capacity * window if replay else 1
        packed = sample(tokens, channels + heads)
        x, beta = packed.split((channels, heads), dim=1)
        forget, gate = sample(tokens, heads, dim) - 2, sample(tokens, heads, dim)
        packed_npu = packed.to(device)
        x_npu, beta_npu = packed_npu.split((channels, heads), dim=1)
        g, z = forget[None].to(device), gate.to(device)
        out = torch.empty_like(g)
        indices = torch.tensor(pages, dtype=torch.int32, device=device)
        starts = torch.tensor(offsets, dtype=torch.int32, device=device)
        counts = torch.tensor(prefix, dtype=commit_dtype, device=device)
        options = {}
        if align:
            # First row crosses after one token, second ends exactly on the boundary.
            mapping = torch.arange(len(pages) - 1, -1, -1, dtype=commit_dtype, device=device)
            table = torch.stack((indices, indices), dim=1).to(commit_dtype)
            computed = torch.zeros_like(counts)
            if replay:
                table[0, 1] = capacity
                computed[:2] = 7
            options = dict(
                request_indices=mapping,
                block_table=table.flip(0),
                num_computed_tokens=computed.flip(0),
                mamba_block_size=builder.kv_cache_spec.block_size,
            )
        if replay:
            if not align:
                indices.copy_(torch.arange(1, capacity + 1, dtype=torch.int32, device=device))
            starts.copy_(torch.arange(capacity + 1, dtype=torch.int32, device=device) * window)
            counts.fill_(1)
            packed_npu.zero_()
            run_step()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                run_step()
            conv.copy_(history)
            checkpoint.copy_(state)
            packed_npu.copy_(packed)
            indices.copy_(torch.tensor(pages, dtype=torch.int32))
            starts.copy_(torch.tensor(offsets, dtype=torch.int32))
            counts.copy_(torch.tensor(prefix[::-1] if align else prefix, dtype=torch.int32))
            out.fill_(float("nan"))
            graph.replay()
            assert out[0, offsets[-1] :].isnan().all()
        else:
            before = checkpoint.clone()
            assert verifier.try_fused(x_npu, g, beta_npu[None], z, conv, checkpoint, records, starts, indices, out)
            assert torch.equal(checkpoint, before)
            context.commit(counts, indices.to(commit_dtype), starts.to(commit_dtype), **options)

        for row, page in enumerate(pages):
            if page:
                destination = capacity if align and replay and row == 0 else page
                qkv = reference(page, slice(offsets[row], offsets[row + 1]), prefix[row], destination)
        torch.testing.assert_close(checkpoint.cpu(), state, rtol=2**-10, atol=2**-16)
        assert torch.equal(conv[:, :3].cpu(), history[:, :3])
        assert torch.equal(conv.cpu()[0], history[0])
        assert torch.equal(conv.cpu()[capacity, 3:], history[capacity, 3:])
        assert torch.equal(checkpoint.cpu()[untouched], untouched_before)

    split_inputs = qkv.to(device).view(1, 1, 3 * heads, dim).chunk(3, dim=2)
    inputs = (*split_inputs, g, beta_npu[None], layer.A_log, layer.dt_bias, layer.kda_lower_bound, checkpoint)
    native_verify = recoverssm.kda_recoverssm_verify
    fallback = Mock(side_effect=AssertionError("unexpected Verify fallback"))
    monkeypatch.setattr(recoverssm, "kda_recoverssm_verify", fallback)
    actual = verifier.verify(*inputs, records, starts, indices, out=None)
    native = native_verify(
        *inputs,
        records.correction,
        records.key_gate,
        starts,
        indices,
        window,
        decay_cache=records.decay_cache,
        normalized_key_cache=records.normalized_key_cache,
    )
    torch.testing.assert_close(actual, native, rtol=2**-6, atol=2**-6)
    assert compile_kernel.call_count == 10
