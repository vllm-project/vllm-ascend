# SPDX-License-Identifier: Apache-2.0
"""Replay a captured six-token KDA verifier input against its unfused reference."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


def load_layer(trace):
    import torch_npu

    layer = SimpleNamespace(
        _conv_state_dim_first=False,
        kda_lower_bound=trace["lower_bound"],
        num_spec=5,
        prefix="model.layers.0.self_attn",
        A_log=trace["A"].npu(),
        dt_bias=trace["dt"].npu(),
        o_norm=SimpleNamespace(weight=trace["nw"].npu(), eps=trace["eps"]),
    )
    for name in ("in_proj_qkvbfg_a", "f_b_proj", "g_b_proj", "o_proj", "q_conv1d", "k_conv1d", "v_conv1d"):
        weight = trace[name].npu()
        fmt = trace[name + "_info"][-1]
        if torch_npu.get_npu_format(weight) != fmt:
            weight = torch_npu.npu_format_cast(weight, fmt)
        setattr(layer, name, SimpleNamespace(weight=weight))
    return layer


def allocate_cache(trace, pages):
    import torch

    page_bytes = trace["layouts"][0][1][0] * 2
    raw = torch.zeros(pages * page_bytes, device="npu", dtype=torch.uint8)
    cache = []
    for idx, dtype in enumerate((torch.bfloat16, torch.float32, torch.float32, torch.bfloat16)):
        shape, stride = trace["layouts"][idx]
        storage = raw.view(dtype)
        offset = trace["offsets"][idx] - trace["offsets"][0] * 2 // storage.element_size()
        assert offset >= 0
        cache.append(storage.as_strided((pages, *shape[1:]), stride, offset))
    return tuple(cache)


def reference_forward(layer, x, ids, slots, accepted, starts, conv_out, conv_weight, decay, bias):
    from torch.nn.functional import linear

    from vllm_ascend.models.glm5next.ops.causal_conv1d import causal_conv1d
    from vllm_ascend.ops.triton.kda.kda import rms_norm_gated
    from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify

    conv, state, correction, kg = layer.kv_cache
    projection = linear(x, layer.in_proj_qkvbfg_a.weight)
    qkv, beta, fa, ga = projection.split([24576, 64, 128, 128], -1)
    fg = linear(fa, layer.f_b_proj.weight).reshape(1, -1, 64, 128)
    gg = linear(ga, layer.g_b_proj.weight).reshape(-1, 64, 128)
    projected = causal_conv1d(
        qkv, conv_weight, conv, starts, ids, run_mode=1, num_accepted_tokens=accepted, output_buffer=conv_out
    )
    q, k, v = [z.reshape(1, -1, 64, 128) for z in projected.split(8192, -1)]
    core = kda_recoverssm_verify(
        q,
        k,
        v,
        fg,
        beta.unsqueeze(0),
        decay,
        bias,
        layer.kda_lower_bound,
        state,
        correction,
        kg,
        starts,
        slots[:, 0],
        6,
    )
    normalized = rms_norm_gated(
        core, gg, layer.o_norm.weight, None, activation="sigmoid", eps=layer.o_norm.eps
    ).reshape(-1, 8192)
    return projection, normalized, linear(normalized, layer.o_proj.weight)


def relative_error(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-20)).item()


def verify_batch(args, batch, trace, layer, conv_weight, decay, bias, results):
    import torch
    import torch_npu

    from vllm_ascend.ops.tilelang.kda import WholeKDA

    pages = 2 * batch + 2
    layer.kv_cache = allocate_cache(trace, pages)
    conv, state, correction, kg = layer.kv_cache
    ids = (2 * torch.arange(batch, device="npu", dtype=torch.int32) + 1).flip((0,)).contiguous()
    ids64 = ids.long()
    batch_indices = torch.arange(batch)

    def batch_data(source):
        return source[batch_indices % source.shape[0]].contiguous().npu()

    x = batch_data(trace["hidden"].reshape(-1, 6, 4096)).reshape(batch * 6, 4096)
    initial = batch_data(trace["conv"])
    checkpoint = batch_data(trace["state"])
    state.index_copy_(0, ids64, checkpoint)
    conv_out = None if trace["conv_meta"]["output_buffer"][0] == "NoneType" else x.new_empty((batch * 6, 24576))
    accepted = batch_data(trace["accepted"]).reshape(batch).int()
    starts = torch.arange(batch + 1, device="npu", dtype=torch.int32) * 6
    # The scheduler stores the checkpoint in the first per-token column.
    slots = ids[:, None].expand(batch, trace["state_index_shape"][1]).contiguous()
    metadata = torch.stack((ids, slots[:, 0], accepted)).int().contiguous()

    print("COMPILING", batch, flush=True)
    if args.workspace == "three-buffer":
        if __package__:
            from .three_buffer import WholeKDA as ThreeBufferWholeKDA
        else:
            from three_buffer import WholeKDA as ThreeBufferWholeKDA

        fused = ThreeBufferWholeKDA(layer)
    else:
        fused = WholeKDA(layer, batch)
    workspace = fused.allocate(x)
    projection, normalized, output = workspace[:3]

    def run():
        return fused(x, metadata, workspace)

    conv.index_copy_(0, ids64, initial)
    p0, y0, out0 = reference_forward(layer, x, ids, slots, accepted, starts, conv_out, conv_weight, decay, bias)
    cache = (conv, correction, kg)
    gold = [t.index_select(0, ids64) for t in cache]
    conv.index_copy_(0, ids64, initial)
    for t in (correction, kg):
        t.index_fill_(0, ids64, float("nan"))
    torch.npu.synchronize()
    print("LAUNCH", batch, flush=True)
    run()
    torch.npu.synchronize()
    live = [t.index_select(0, ids64) for t in cache]
    active_projection = projection[: x.shape[0], : p0.shape[1]]
    names = ("in_proj", "gated_norm", "o_proj", "conv", "correction", "kg")
    outputs = (active_projection, normalized, output[: x.shape[0]], *live)
    errors = {name: relative_error(t, ref) for name, t, ref in zip(names, outputs, (p0, y0, out0, *gold))}
    results[batch] = {
        "errors": errors,
        "checkpoint_unchanged": torch.equal(state.index_select(0, ids64), checkpoint),
        "device": torch.npu.get_device_name(0),
    }
    print("CHECK", batch, results[batch], flush=True)
    args.out.write_text(json.dumps(results, indent=2))
    assert errors["o_proj"] < 0.012
    assert all(errors[key] < 0.003 for key in ("in_proj", "conv", "correction", "kg"))
    assert results[batch]["checkpoint_unchanged"]
    unused = torch.arange(0, pages, 2, device="npu")
    assert not any(t.index_select(0, unused).count_nonzero().item() for t in layer.kv_cache)

    for trial in range(args.stress):
        conv.index_copy_(0, ids64, initial)
        for scratch in workspace:
            scratch.fill_(float("nan"))
        actual = run()
        assert relative_error(actual, out0) < 0.012, (batch, trial, "o_proj", relative_error(actual, out0))
        assert relative_error(active_projection, p0) < 0.003 and relative_error(normalized, y0) < 0.012, (
            batch,
            trial,
            "projection workspace",
        )
        assert all(relative_error(t.index_select(0, ids64), g) < 0.003 for t, g in zip(cache, gold))
        assert torch.equal(state.index_select(0, ids64), checkpoint)
    if args.profile:
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(args.profile),
        ) as prof:
            run()
            torch.npu.synchronize()
            prof.step()
    if args.mstx:
        for rep in range(-4, 11):
            conv.index_copy_(0, ids64, initial)
            torch.npu.synchronize()
            if rep >= 0:
                mark = torch_npu.npu.mstx.range_start(f"KDATIME_{batch}_whole_{rep}")
            run()
            torch.npu.synchronize()
            if rep >= 0:
                torch_npu.npu.mstx.range_end(mark)


def main(default_workspace="five-buffer"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", default="trace.pt")
    parser.add_argument("--batches", default="10")
    parser.add_argument("--profile")
    parser.add_argument("--mstx", action="store_true")
    parser.add_argument("--workspace", choices=("three-buffer", "five-buffer"), default=default_workspace)
    parser.add_argument(
        "--stress", type=int, help="Repeat checks with poisoned scratch buffers (default: 0 for three, 2 for five)."
    )
    args = parser.parse_args()
    if args.stress is None:
        args.stress = 0 if args.workspace == "three-buffer" else 2

    import torch

    # Import the extension to register the NPU device with PyTorch.
    import torch_npu  # noqa: F401

    with torch.inference_mode():
        torch.npu.set_device(0)
        trace = torch.load(args.trace, map_location="cpu", weights_only=False)
        assert trace["conv_ids"].min().item() > 0 and trace["state_ids"].min().item() > 0
        assert trace["state"].float().abs().max().item() > 0
        layer = load_layer(trace)
        conv_weight = torch.cat([m.weight.reshape(8192, 4) for m in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)])
        conv_weight = conv_weight.T.to(torch.bfloat16).contiguous()
        decay = layer.A_log.reshape(-1).float().contiguous()
        bias = layer.dt_bias.reshape(64, 128).float().contiguous()
        print("DEVICE", torch.npu.get_device_name(0), "LAYOUT", trace["layouts"], flush=True)
        names = ("in_proj_qkvbfg_a", "f_b_proj", "g_b_proj", "o_proj")
        print("WEIGHTS", [(name, trace[name + "_info"]) for name in names], flush=True)
        results = {}
        for batch in map(int, args.batches.split(",")):
            verify_batch(args, batch, trace, layer, conv_weight, decay, bias, results)


if __name__ == "__main__":
    main()
