# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the native W4 kernel to recurrent Verify on identical BF16 activations."""

import argparse
import ctypes
from functools import partial
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext, kda_recoverssm_verify
from vllm_ascend.utils import enable_custom_op

DEFAULT_HEADS, DIM, WINDOW = 6, 128, 4
GATE_BOUND = -5.0
BLOCKS = 24
VECTOR_LANES = 2


def use_recurrent_verify(lengths, pages, heads):
    """Route sparse small H6 batches using the host's existing workload metadata."""
    if heads != 6 or len(lengths) > 9:
        return False
    # Invalid pages and empty windows do not contribute work to recurrent Verify.
    # On A3 the native kernel's fixed overhead dominates at this measured cutoff.
    valid_tokens = sum(length for length, page in zip(lengths, pages, strict=True) if page > 0)
    return valid_tokens <= 11


def native_launcher(library_path):
    library = ctypes.CDLL(str(library_path.resolve()))
    launch = library.launch_paged_raw_verify
    launch.argtypes = (
        [ctypes.c_void_p] * 15
        + [ctypes.c_uint32] * 5
        + [
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
    )
    launch.restype = None
    return launch


def capture(invoke):
    for _ in range(5):
        invoke()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        invoke()
    for _ in range(5):
        graph.replay()
    return graph


def time_graph(graph, replays):
    begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    begin.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / replays


def check_commit(records, state, a, bias, starts, pages, accepted):
    heads = state.shape[1]
    conv_shape = (state.shape[0], 3 * heads * DIM, WINDOW + 2)
    if not is_conv_state_dim_first():
        conv_shape = (conv_shape[0], conv_shape[2], conv_shape[1])
    conv = torch.zeros(conv_shape, device="npu", dtype=torch.bfloat16)
    checkpoint = state.clone()
    layer = SimpleNamespace(
        kv_cache=(conv, checkpoint),
        recoverssm_records=SimpleNamespace(
            correction=records[1], key_gate=records[2], decay_cache=None, normalized_key_cache=None
        ),
        A_log=a,
        dt_bias=bias,
        gate_lower_bound=GATE_BOUND,
        local_num_heads=heads,
        head_dim=DIM,
    )
    context = KDARecoverSSMCommitContext.create([layer], spec_query_len=WINDOW, max_num_reqs=pages.numel())
    context.commit(accepted, pages, starts)
    return checkpoint


def run(launchers, batch, heads, profile="full", *, replays=12, rounds=3, check_dispatch=False, check_registered=False):
    if profile == "full":
        lengths = [WINDOW] * batch
    elif profile == "short":
        lengths = [2] * batch
    elif profile == "single-token":
        lengths = [1] * batch
    else:
        lengths = [i % (WINDOW + 1) for i in range(batch)]
    page_list = list(range(batch, 0, -1))
    if profile == "mixed-invalid":
        page_list[-2] = 0
        page_list[-1] = -1
    starts = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32).npu()
    page_table = torch.full((batch, WINDOW), -1, device="npu", dtype=torch.int32)
    page_table[:, 0] = torch.tensor(page_list, device="npu", dtype=torch.int32)
    pages = page_table[:, 0]
    packed = torch.randn((1, sum(lengths), 3 * heads * DIM), device="npu", dtype=torch.bfloat16)
    q, k, v = (part.unflatten(-1, (heads, DIM)) for part in packed.chunk(3, dim=-1))
    gate = torch.randn(q.shape, device="npu", dtype=torch.bfloat16)
    beta = torch.randn(q.shape[:-1], device="npu", dtype=torch.bfloat16)
    a = torch.randn(heads, device="npu", dtype=torch.float32) * 0.2
    bias = torch.randn(heads, DIM, device="npu", dtype=torch.float32) * 0.2
    state = torch.randn(batch + 1, heads, DIM, DIM, device="npu", dtype=torch.float32) * 0.1
    saved_state = state.clone()
    tasks = batch * heads
    pairs = (tasks + VECTOR_LANES - 1) // VECTOR_LANES
    pairs_per_block = (pairs + BLOCKS - 1) // BLOCKS
    blocks = (pairs + pairs_per_block - 1) // pairs_per_block
    probes = torch.empty((2 * blocks, 4 * WINDOW, DIM), device="npu", dtype=torch.float32)
    projection = torch.empty_like(probes)

    def allocate_records():
        out = torch.full(q.shape, torch.nan, device="npu", dtype=q.dtype)
        correction = torch.full((batch, heads, WINDOW, DIM), -99, device="npu", dtype=torch.float32)
        key_gate = torch.full((batch, heads, WINDOW, 2 * DIM), -99, device="npu", dtype=q.dtype)
        return out, correction, key_gate

    baseline = allocate_records()
    candidates = [allocate_records() for _ in launchers]
    registered_records = None
    uses_registered_op = False

    def verify(records, allow_a3_fused=False):
        kda_recoverssm_verify(
            q,
            k,
            v,
            gate,
            beta,
            a,
            bias,
            GATE_BOUND,
            state,
            records[1],
            records[2],
            starts,
            pages,
            WINDOW,
            records[0],
            allow_a3_fused=allow_a3_fused,
        )

    def native(launch, pointers):
        launch(
            *pointers,
            batch * heads,
            heads,
            q.stride(1),
            beta.stride(1),
            pages.stride(0),
            GATE_BOUND,
            blocks,
            torch.npu.current_stream().npu_stream,
        )

    def check(candidate):
        # Graph inputs may contain both null-page tokens and untouched padding.
        torch.testing.assert_close(candidate[0].float(), baseline[0].float(), atol=0.0005, rtol=0.008, equal_nan=True)
        torch.testing.assert_close(candidate[1], baseline[1], atol=0.00002, rtol=0.001)
        torch.testing.assert_close(candidate[2], baseline[2], rtol=0, atol=0)
        torch.testing.assert_close(state, saved_state, rtol=0, atol=0)

    invocations = [partial(verify, baseline)]
    names = [name for name, _ in launchers]
    invocations[0]()
    for (_, launch), candidate in zip(launchers, candidates, strict=True):
        pointers = tuple(
            tensor.data_ptr()
            for tensor in (state, pages, starts, q, k, v, gate, beta, a, bias, *candidate, probes, projection)
        )
        invoke = partial(native, launch, pointers)
        invoke()
        check(candidate)
        invocations.append(invoke)
    if check_dispatch:
        use_recurrent = use_recurrent_verify(lengths, page_list, heads)
        selected = 0 if use_recurrent else 1
        backend = "recurrent" if use_recurrent else names[0]
        selected_records = baseline if use_recurrent else candidates[0]
        invocations.append(invocations[selected])
        candidates.append(selected_records)
        names.append(f"dispatch:{backend}")
    if check_registered:
        registered_records = allocate_records()
        invoke = partial(verify, registered_records, allow_a3_fused=True)
        op = torch.ops._C_ascend.a3_kda_verify
        uses_registered_op = heads == 6 and 1 <= batch <= 32 and sum(lengths) == batch * WINDOW
        with patch.object(torch.ops._C_ascend, "a3_kda_verify", wraps=op) as registered:
            verify(baseline)
            registered.assert_not_called()
            invoke()
            assert registered.call_count == int(uses_registered_op)
        check(registered_records)
        invocations.append(invoke)
        candidates.append(registered_records)
        names.append("registered" if uses_registered_op else "registered-fallback")
    print(f"B{batch} H{heads} profile={profile} eager accuracy OK", flush=True)
    graphs = tuple(capture(invoke) for invoke in invocations)
    samples = [[] for _ in graphs]
    for round_index in range(max(rounds, len(graphs))):
        for offset in range(len(graphs)):
            index = (round_index + offset) % len(graphs)
            samples[index].append(time_graph(graphs[index], replays))
    a_us = mean(samples[0])
    for name, candidate, b_samples in zip(names, candidates, samples[1:], strict=True):
        check(candidate)
        b_us = mean(b_samples)
        print(
            f"B{batch} H{heads} profile={profile} graph accuracy OK baseline_us={a_us:.3f} native_us={b_us:.3f} "
            f"reduction={1.0 - b_us / a_us:.2%} kernel={name} samples={(samples[0], b_samples)}",
            flush=True,
        )

    def check_accepted_prefix(candidate, current_lengths, current_pages):
        counts = [
            min(length, 1 + row % WINDOW) if page > 0 else 0
            for row, (length, page) in enumerate(zip(current_lengths, current_pages, strict=True))
        ]
        accepted = torch.tensor(counts, device="npu", dtype=torch.int32)
        expected = check_commit(baseline, state, a, bias, starts, pages, accepted)
        actual = check_commit(candidate, state, a, bias, starts, pages, accepted)
        torch.testing.assert_close(actual, expected, atol=0.00002, rtol=0.001)

    for name, candidate in zip(names, candidates, strict=True):
        check_accepted_prefix(candidate, lengths, page_list)
        print(f"accepted-prefix Commit accuracy OK kernel={name}", flush=True)

    if uses_registered_op:
        # Change the metadata in the captured buffers. Exercise both active and
        # null pages with tokens, empty rows, different checkpoint pages, and a
        # graph replay with no active requests.
        mixed_lengths = ([4, 2, 0, 1, 3] * batch)[:batch]
        swapped_pages = list(reversed(page_list))
        if batch > 1:
            swapped_pages[1] = 0
        if batch > 3:
            swapped_pages[3] = -1
        graph = graphs[-1]
        for replay_lengths, replay_pages in (
            (mixed_lengths, swapped_pages),
            ([0] * batch, [0] * batch),
            (lengths, page_list),
        ):
            starts.copy_(torch.tensor([0, *replay_lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32))
            pages.copy_(torch.tensor(replay_pages, dtype=torch.int32))
            for out, correction, key_gate in (baseline, registered_records):
                out.fill_(torch.nan)
                correction.fill_(-99)
                key_gate.fill_(-99)
            verify(baseline)
            graph.replay()
            check(registered_records)
            check_accepted_prefix(registered_records, replay_lengths, replay_pages)
        print("registered ACLGraph replay with changed lengths and pages and accepted-prefix Commit OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, nargs="+", default=[], help="Compare standalone kernel libraries.")
    parser.add_argument("--batches", type=int, nargs="+", default=(9, 16, 32, 33))
    parser.add_argument("--heads", type=int, default=DEFAULT_HEADS)
    parser.add_argument("--ragged", action="store_true")
    parser.add_argument("--short-window-sweep", action="store_true")
    parser.add_argument(
        "--check-dispatch", action="store_true", help="Also time dispatch with the first native library."
    )
    parser.add_argument("--registered", action="store_true", help="Test the packaged operator alongside --library.")
    parser.add_argument("--replays", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.replays, args.rounds, args.heads, *args.batches) < 1:
        parser.error("--replays, --rounds, --heads and --batches must be positive")
    if args.check_dispatch and not args.library:
        parser.error("--check-dispatch requires --library")
    torch.manual_seed(123)
    torch.npu.set_device(0)
    check_registered = args.registered or not args.library
    if check_registered:
        if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "a3_kda_verify"):
            raise RuntimeError("The installed vllm-ascend package did not register the A3 Verify operator")
    launchers = [(path.stem, native_launcher(path)) for path in args.library]
    run_case = partial(
        run,
        launchers,
        heads=args.heads,
        replays=args.replays,
        rounds=args.rounds,
        check_dispatch=args.check_dispatch,
        check_registered=check_registered,
    )
    for size in args.batches:
        run_case(size)
    if args.ragged:
        run_case(9, profile="mixed-invalid")
    if args.short_window_sweep:
        run_case(9, profile="short")
        run_case(9, profile="mixed-valid")
        if args.check_dispatch:
            run_case(9, profile="single-token")
