# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU accuracy, lifecycle, compact-slot, and NPUGraph tests for Fused Mode B GDN ReplaySSM in vLLM-Ascend."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.gdn_fused_replayssm_state import (
    clear_gdn_fused_replayssm_registry,
    gdn_fused_replayssm_flush_slots,
    gdn_fused_replayssm_on_prefill,
    gdn_fused_replayssm_run_verify,
    get_or_create_gdn_fused_replayssm_state,
)
from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
from vllm_ascend.ops.tilelang.gdn_recoverssm_adapter import gdn_recoverssm_verify


def _make_fake_layer(
    *,
    prefix: str,
    vllm_config,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    num_blocks: int,
    spec_query_len: int,
    state_dtype: torch.dtype,
    device: torch.device,
    use_fused: bool,
    padded_block_stride: bool = False,
):
    conv_channels = 2 * hk * dk + hv * dv
    conv_width = 3 + (spec_query_len - 1)
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    conv_shape = (
        (num_blocks, conv_channels, conv_width)
        if is_conv_state_dim_first()
        else (num_blocks, conv_width, conv_channels)
    )
    conv = torch.zeros(conv_shape, dtype=torch.bfloat16, device=device)

    if padded_block_stride:
        # Simulate vLLM hybrid KV pool padded block stride (> nv * dv * dk)
        raw = torch.zeros((num_blocks, hv + 4, dv, dk), dtype=state_dtype, device=device)
        checkpoint = raw[:, :hv, :, :]
    else:
        checkpoint = torch.zeros((num_blocks, hv, dv, dk), dtype=state_dtype, device=device)

    kv_cache: tuple[torch.Tensor, ...]
    if use_fused:
        kv_cache = (conv, checkpoint)
    else:
        replay = torch.zeros((num_blocks, hv, spec_query_len, dv + dk + 1), dtype=torch.float32, device=device)
        kv_cache = (conv, checkpoint, replay)

    return SimpleNamespace(
        prefix=prefix,
        vllm_config=vllm_config,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        tp_size=1,
        num_spec=spec_query_len - 1,
        use_gdn_recoverssm=True,
        use_gdn_fused_replayssm=use_fused,
        kv_cache=kv_cache,
    )


def _gen_step_inputs(
    *,
    batch: int,
    spec_query_len: int,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    device: torch.device,
    gen: torch.Generator,
):
    T = batch * spec_query_len
    A_log = torch.randn((hv,), generator=gen, dtype=torch.float32).to(device) * 0.3 - 0.5
    dt_bias = torch.randn((hv,), generator=gen, dtype=torch.float32).to(device) * 0.2
    a = (torch.randn((T, hv), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
    b = (torch.randn((T, hv), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
    q = (torch.randn((1, T, hk, dk), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
    k = (torch.randn((1, T, hk, dk), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
    v = (torch.randn((1, T, hv, dv), generator=gen, dtype=torch.float32) * 0.3).to(device=device, dtype=torch.bfloat16)
    return A_log, a, b, dt_bias, q, k, v


def _parametrize(*args, **kwargs):
    if pytest is None:
        return lambda fn: fn
    return pytest.mark.parametrize(*args, **kwargs)


@_parametrize(
    "hk,hv,state_dtype,padded_stride,use_compact",
    [
        (16, 32, torch.float32, False, False),
        (16, 32, torch.bfloat16, True, False),
        (16, 16, torch.float32, True, True),
    ],
)
def test_multilayer_fused_vs_recoverssm_parity(hk, hv, state_dtype, padded_stride, use_compact):
    """Compare 4-layer Fused Mode B vs original RecoverSSM (Verify+Commit) over 12 spec steps."""
    clear_gdn_fused_replayssm_registry()
    device = torch.device("npu:0")
    dk = dv = 128
    spec_query_len = 4
    num_layers = 4
    batch = 6
    num_blocks = 80 if use_compact else 16
    max_compact_slots = 12 if use_compact else None

    ref_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        additional_config={"replayssm_config": {"fused_modeb": False}},
        cache_config=SimpleNamespace(use_replayssm=True, enable_prefix_caching=False),
    )
    fused_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        additional_config={
            "replayssm_config": {
                "fused_modeb": True,
                "max_compact_slots": max_compact_slots,
            }
        },
        cache_config=SimpleNamespace(use_replayssm=True, enable_prefix_caching=False),
    )

    ref_layers = [
        _make_fake_layer(
            prefix=f"layer_{layer_idx}",
            vllm_config=ref_cfg,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            num_blocks=num_blocks,
            spec_query_len=spec_query_len,
            state_dtype=state_dtype,
            device=device,
            use_fused=False,
            padded_block_stride=padded_stride,
        )
        for layer_idx in range(num_layers)
    ]
    fused_layers = [
        _make_fake_layer(
            prefix=f"layer_{layer_idx}",
            vllm_config=fused_cfg,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            num_blocks=num_blocks,
            spec_query_len=spec_query_len,
            state_dtype=state_dtype,
            device=device,
            use_fused=True,
            padded_block_stride=padded_stride,
        )
        for layer_idx in range(num_layers)
    ]

    # Seed identical initial checkpoint states
    gen = torch.Generator(device="cpu").manual_seed(20261228)
    for layer_idx in range(num_layers):
        init_st = (torch.randn((num_blocks, hv, dv, dk), generator=gen, dtype=torch.float32) * 0.1).to(
            device=device, dtype=state_dtype
        )
        init_st[0].zero_()
        ref_layers[layer_idx].kv_cache[1].copy_(init_st)
        fused_layers[layer_idx].kv_cache[1].copy_(init_st)

    ref_ctx = GDNRecoverSSMCommitContext.create(ref_layers, spec_query_len=spec_query_len, max_num_reqs=16)
    fused_ctx = GDNRecoverSSMCommitContext.create(fused_layers, spec_query_len=spec_query_len, max_num_reqs=16)
    assert fused_ctx.use_fused_replayssm is True
    assert ref_ctx.use_fused_replayssm is False

    # Include a null padding slot (0) in the batch to test null-block masking!
    active_slots = [5, 19, 37, 0, 51, 73] if use_compact else [1, 2, 3, 0, 5, 6]
    state_indices = torch.tensor(active_slots, dtype=torch.int32, device=device)
    query_start_loc = torch.arange(0, (batch + 1) * spec_query_len, spec_query_len, dtype=torch.int32, device=device)

    # Simulate prefill registration on fused layers
    valid_prefill = torch.tensor([s for s in active_slots if s > 0], dtype=torch.int32, device=device)
    for layer_idx in range(num_layers):
        gdn_fused_replayssm_on_prefill(fused_layers[layer_idx], fused_layers[layer_idx].kv_cache[1], valid_prefill)

    # Run 12 consecutive spec-decode steps with varying acceptance counts (0..4)
    acc_schedules = [
        [4, 2, 1, 3, 0, 4],
        [1, 4, 0, 2, 3, 1],
        [0, 0, 4, 1, 2, 3],
        [3, 1, 2, 4, 4, 0],
        [2, 3, 1, 0, 1, 4],
        [4, 4, 4, 4, 4, 4],
        [0, 1, 0, 1, 0, 1],
        [2, 2, 3, 2, 1, 3],
        [1, 0, 2, 3, 4, 2],
        [3, 4, 1, 0, 2, 1],
        [4, 1, 3, 2, 0, 4],
        [2, 3, 4, 1, 3, 2],
    ]

    max_out_diff = 0.0
    for step, acc_list in enumerate(acc_schedules):
        for layer_idx in range(num_layers):
            A_log, a, b, dt_bias, q, k, v = _gen_step_inputs(
                batch=batch,
                spec_query_len=spec_query_len,
                hk=hk,
                hv=hv,
                dk=dk,
                dv=dv,
                device=device,
                gen=gen,
            )
            out_ref = gdn_recoverssm_verify(
                A_log,
                a,
                b,
                dt_bias,
                q,
                k,
                v,
                checkpoint_state=ref_layers[layer_idx].kv_cache[1],
                replay_cache=ref_layers[layer_idx].kv_cache[2],
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                spec_query_len=spec_query_len,
                use_tilelang=False,
            )
            out_fused = gdn_fused_replayssm_run_verify(
                fused_layers[layer_idx],
                A_log,
                a,
                b,
                dt_bias,
                q,
                k,
                v,
                checkpoint_state=fused_layers[layer_idx].kv_cache[1],
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                spec_query_len=spec_query_len,
            )
            diff = (out_ref.float() - out_fused.float()).abs().max().item()
            max_out_diff = max(max_out_diff, diff)
            tol = 2.5e-2 if state_dtype == torch.bfloat16 else 1.5e-2
            assert diff < tol, f"step={step} layer={layer_idx} out_diff={diff:.4e} >= {tol}"

        acc_tensor = torch.tensor(acc_list, dtype=torch.int32, device=device)
        ref_ctx.commit(acc_tensor, state_indices, query_start_loc, commit_conv=False)
        fused_ctx.commit(acc_tensor, state_indices, query_start_loc, commit_conv=False)

    # Flush pending step-11 deltas on fused layers and verify final checkpoint states match!
    for layer_idx in range(num_layers):
        gdn_fused_replayssm_flush_slots(fused_layers[layer_idx], fused_layers[layer_idx].kv_cache[1], state_indices)

    max_state_diff = 0.0
    for layer_idx in range(num_layers):
        for s in active_slots:
            if s == 0:
                assert (fused_layers[layer_idx].kv_cache[1][0] == 0).all()
                continue
            st_diff = (
                (ref_layers[layer_idx].kv_cache[1][s].float() - fused_layers[layer_idx].kv_cache[1][s].float())
                .abs()
                .max()
                .item()
            )
            max_state_diff = max(max_state_diff, st_diff)
            st_tol = 3.0e-2 if state_dtype == torch.bfloat16 else 1.5e-2
            assert st_diff < st_tol, f"layer={layer_idx} slot={s} state_diff={st_diff:.4e} >= {st_tol}"

    st_obj = get_or_create_gdn_fused_replayssm_state(fused_layers[0], fused_layers[0].kv_cache[1])
    assert st_obj.coordinator._verify_steps == len(acc_schedules)
    assert st_obj.coordinator._commit_steps == len(acc_schedules)
    assert st_obj.coordinator._flush_steps == 1
    print(
        f"[PASS] parity hk={hk} hv={hv} dtype={state_dtype} padded={padded_stride} compact={use_compact}: "
        f"max_out_diff={max_out_diff:.4e}, max_state_diff={max_state_diff:.4e}"
    )


def test_multilayer_npugraph_capture_and_replay():
    """Verify multi-layer Fused Mode B under torch.npu.NPUGraph capture + 10-step replay."""
    clear_gdn_fused_replayssm_registry()
    device = torch.device("npu:0")
    hk, hv, dk, dv = 16, 32, 128, 128
    spec_query_len = 4
    num_layers = 2
    batch = 4
    num_blocks = 16

    cfg_ref = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        additional_config={"replayssm_config": {"fused_modeb": False}},
        cache_config=SimpleNamespace(use_replayssm=True, enable_prefix_caching=False),
    )
    cfg_fused = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        additional_config={"replayssm_config": {"fused_modeb": True}},
        cache_config=SimpleNamespace(use_replayssm=True, enable_prefix_caching=False),
    )

    ref_layers = [
        _make_fake_layer(
            prefix=f"g_layer_{layer_idx}",
            vllm_config=cfg_ref,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            num_blocks=num_blocks,
            spec_query_len=spec_query_len,
            state_dtype=torch.float32,
            device=device,
            use_fused=False,
        )
        for layer_idx in range(num_layers)
    ]
    fused_layers = [
        _make_fake_layer(
            prefix=f"g_layer_{layer_idx}",
            vllm_config=cfg_fused,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            num_blocks=num_blocks,
            spec_query_len=spec_query_len,
            state_dtype=torch.float32,
            device=device,
            use_fused=True,
        )
        for layer_idx in range(num_layers)
    ]

    ref_ctx = GDNRecoverSSMCommitContext.create(ref_layers, spec_query_len=spec_query_len, max_num_reqs=16)
    fused_ctx = GDNRecoverSSMCommitContext.create(fused_layers, spec_query_len=spec_query_len, max_num_reqs=16)

    gen = torch.Generator(device="cpu").manual_seed(9988)
    # Static graph input buffers
    static_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    static_qsl = torch.arange(0, (batch + 1) * spec_query_len, spec_query_len, dtype=torch.int32, device=device)
    static_inputs = [
        _gen_step_inputs(batch=batch, spec_query_len=spec_query_len, hk=hk, hv=hv, dk=dk, dv=dv, device=device, gen=gen)
        for _ in range(num_layers)
    ]
    static_outs = [
        torch.empty((1, batch * spec_query_len, hv, dv), dtype=torch.bfloat16, device=device) for _ in range(num_layers)
    ]

    # Warmup on eager stream before NPUGraph capture
    for layer_idx in range(num_layers):
        A_log, a, b, dt_bias, q, k, v = static_inputs[layer_idx]
        _ = gdn_fused_replayssm_run_verify(
            fused_layers[layer_idx],
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            checkpoint_state=fused_layers[layer_idx].kv_cache[1],
            query_start_loc=static_qsl,
            state_indices=static_indices,
            spec_query_len=spec_query_len,
        )
    torch.npu.synchronize()

    # Capture multi-layer forward pass into NPUGraph
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for layer_idx in range(num_layers):
            A_log, a, b, dt_bias, q, k, v = static_inputs[layer_idx]
            out_l = gdn_fused_replayssm_run_verify(
                fused_layers[layer_idx],
                A_log,
                a,
                b,
                dt_bias,
                q,
                k,
                v,
                checkpoint_state=fused_layers[layer_idx].kv_cache[1],
                query_start_loc=static_qsl,
                state_indices=static_indices,
                spec_query_len=spec_query_len,
            )
            static_outs[layer_idx].copy_(out_l)
    torch.npu.synchronize()

    # Reset states cleanly after capture and run 10-step replay vs eager RecoverSSM
    for layer_idx in range(num_layers):
        init_st = (torch.randn((num_blocks, hv, dv, dk), generator=gen, dtype=torch.float32) * 0.1).to(device)
        init_st[0].zero_()
        ref_layers[layer_idx].kv_cache[1].copy_(init_st)
        fused_layers[layer_idx].kv_cache[1].copy_(init_st)
        gdn_fused_replayssm_on_prefill(fused_layers[layer_idx], fused_layers[layer_idx].kv_cache[1], static_indices)

    max_diff = 0.0
    for step in range(10):
        step_inputs = [
            _gen_step_inputs(
                batch=batch, spec_query_len=spec_query_len, hk=hk, hv=hv, dk=dk, dv=dv, device=device, gen=gen
            )
            for _ in range(num_layers)
        ]
        for layer_idx in range(num_layers):
            for dst, src in zip(static_inputs[layer_idx], step_inputs[layer_idx]):
                dst.copy_(src)

        g.replay()

        for layer_idx in range(num_layers):
            A_log, a, b, dt_bias, q, k, v = step_inputs[layer_idx]
            out_ref = gdn_recoverssm_verify(
                A_log,
                a,
                b,
                dt_bias,
                q,
                k,
                v,
                checkpoint_state=ref_layers[layer_idx].kv_cache[1],
                replay_cache=ref_layers[layer_idx].kv_cache[2],
                query_start_loc=static_qsl,
                state_indices=static_indices,
                spec_query_len=spec_query_len,
                use_tilelang=False,
            )
            diff = (out_ref.float() - static_outs[layer_idx].float()).abs().max().item()
            max_diff = max(max_diff, diff)
            assert diff < 1.5e-2, f"NPUGraph step={step} layer={layer_idx} diff={diff:.4e}"

        acc = torch.tensor([(step + i) % 5 for i in range(batch)], dtype=torch.int32, device=device)
        ref_ctx.commit(acc, static_indices, static_qsl, commit_conv=False)
        fused_ctx.commit(acc, static_indices, static_qsl, commit_conv=False)

    for layer_idx in range(num_layers):
        gdn_fused_replayssm_flush_slots(fused_layers[layer_idx], fused_layers[layer_idx].kv_cache[1], static_indices)
        st_diff = (ref_layers[layer_idx].kv_cache[1][1:5] - fused_layers[layer_idx].kv_cache[1][1:5]).abs().max().item()
        assert st_diff < 1.5e-2, f"NPUGraph final state layer={layer_idx} diff={st_diff:.4e}"

    print(f"[PASS] NPUGraph 10-step replay max_out_diff={max_diff:.4e}")


def test_shared_coordinator_consecutive_prefill_flush_and_eviction():
    """Verify O(1) shared coordinator, consecutive prefills on static buffer, temp flush, and eviction flush."""
    clear_gdn_fused_replayssm_registry()
    device = torch.device("npu:0")
    hk, hv, dk, dv = 8, 16, 128, 128
    spec_query_len = 4
    num_layers = 3
    num_blocks = 32
    max_compact_slots = 4

    fused_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        additional_config={"replayssm_config": {"fused_modeb": True, "max_compact_slots": max_compact_slots}},
        cache_config=SimpleNamespace(use_replayssm=True, enable_prefix_caching=False),
    )
    layers = [
        _make_fake_layer(
            prefix=f"shared_layer_{layer_idx}",
            vllm_config=fused_cfg,
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            num_blocks=num_blocks,
            spec_query_len=spec_query_len,
            state_dtype=torch.float32,
            device=device,
            use_fused=True,
        )
        for layer_idx in range(num_layers)
    ]
    ref_layers = [
        _make_fake_layer(
            prefix=f"ref_shared_layer_{layer_idx}",
            vllm_config=SimpleNamespace(
                scheduler_config=SimpleNamespace(max_num_seqs=8),
                additional_config={"replayssm_config": {"fused_modeb": False}},
                cache_config=SimpleNamespace(use_replayssm=True, enable_prefix_caching=False),
            ),
            hk=hk,
            hv=hv,
            dk=dk,
            dv=dv,
            num_blocks=num_blocks,
            spec_query_len=spec_query_len,
            state_dtype=torch.float32,
            device=device,
            use_fused=False,
        )
        for layer_idx in range(num_layers)
    ]

    gen = torch.Generator(device="cpu").manual_seed(4242)
    for layer_idx in range(num_layers):
        init_st = (torch.randn((num_blocks, hv, dv, dk), generator=gen, dtype=torch.float32) * 0.05).to(device)
        init_st[0].zero_()
        layers[layer_idx].kv_cache[1].copy_(init_st)
        ref_layers[layer_idx].kv_cache[1].copy_(init_st)

    # 1. All 3 layers must share ONE coordinator despite distinct per-layer KV storages (P1-1).
    states = [
        get_or_create_gdn_fused_replayssm_state(layers[layer_idx], layers[layer_idx].kv_cache[1])
        for layer_idx in range(num_layers)
    ]
    assert len({id(s.coordinator) for s in states}) == 1, "Layers must share a single coordinator"
    coord = states[0].coordinator
    assert coord.use_compact_map is True

    # 2. Consecutive prefills reusing the EXACT SAME static tensor data_ptr() must both map slots (P0-7).
    static_prefill_buf = torch.tensor([2, 3], dtype=torch.int32, device=device)
    for layer_idx in range(num_layers):
        gdn_fused_replayssm_on_prefill(layers[layer_idx], layers[layer_idx].kv_cache[1], static_prefill_buf)
    static_prefill_buf.copy_(torch.tensor([4, 5], dtype=torch.int32, device=device))
    for layer_idx in range(num_layers):
        gdn_fused_replayssm_on_prefill(layers[layer_idx], layers[layer_idx].kv_cache[1], static_prefill_buf)
    mapped = coord.slot_to_buf[2:6].cpu().tolist()
    assert all(m > 0 for m in mapped) and len(set(mapped)) == 4, f"Expected 4 distinct compact slots, got {mapped}"

    # 3. Verify + commit on slots [2, 3, 4, 5], then flush with fresh per-layer tensors + active_mask (P0-8).
    ref_ctx = GDNRecoverSSMCommitContext.create(ref_layers, spec_query_len=spec_query_len, max_num_reqs=8)
    fused_ctx = GDNRecoverSSMCommitContext.create(layers, spec_query_len=spec_query_len, max_num_reqs=8)
    batch_idx = torch.tensor([2, 3, 4, 5], dtype=torch.int32, device=device)
    qsl = torch.arange(0, 5 * spec_query_len, spec_query_len, dtype=torch.int32, device=device)
    for layer_idx in range(num_layers):
        A_log, a, b, dt_bias, q, k, v = _gen_step_inputs(
            batch=4, spec_query_len=spec_query_len, hk=hk, hv=hv, dk=dk, dv=dv, device=device, gen=gen
        )
        gdn_recoverssm_verify(
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            checkpoint_state=ref_layers[layer_idx].kv_cache[1],
            replay_cache=ref_layers[layer_idx].kv_cache[2],
            query_start_loc=qsl,
            state_indices=batch_idx,
            spec_query_len=spec_query_len,
            use_tilelang=False,
        )
        gdn_fused_replayssm_run_verify(
            layers[layer_idx],
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            checkpoint_state=layers[layer_idx].kv_cache[1],
            query_start_loc=qsl,
            state_indices=batch_idx,
            spec_query_len=spec_query_len,
        )
    acc = torch.tensor([4, 3, 2, 1], dtype=torch.int32, device=device)
    ref_ctx.commit(acc, batch_idx, qsl, commit_conv=False)
    fused_ctx.commit(acc, batch_idx, qsl, commit_conv=False)

    # Flush ONLY slot 3 via active_mask using distinct fresh tensors per layer!
    amask = torch.tensor([False, True, False, False], dtype=torch.bool, device=device)
    for layer_idx in range(num_layers):
        fresh_idx = batch_idx.clone()
        gdn_fused_replayssm_flush_slots(
            layers[layer_idx], layers[layer_idx].kv_cache[1], fresh_idx, active_mask=amask, tag="resumed_prefill"
        )
    for layer_idx in range(num_layers):
        diff3 = (ref_layers[layer_idx].kv_cache[1][3] - layers[layer_idx].kv_cache[1][3]).abs().max().item()
        assert diff3 < 1.5e-2, f"Masked flush failed on layer={layer_idx} slot=3: diff={diff3:.4e}"

    # 4. Prefill slots [6, 7] exceeding max_compact_slots=4 must flush evicted slots [2, 3] across ALL layers (P0-6)!
    new_prefill = torch.tensor([6, 7], dtype=torch.int32, device=device)
    for layer_idx in range(num_layers):
        gdn_fused_replayssm_on_prefill(layers[layer_idx], layers[layer_idx].kv_cache[1], new_prefill)
    for layer_idx in range(num_layers):
        diff2 = (ref_layers[layer_idx].kv_cache[1][2] - layers[layer_idx].kv_cache[1][2]).abs().max().item()
        assert diff2 < 1.5e-2, f"Eviction flush failed on layer={layer_idx} slot=2: diff={diff2:.4e}"

    print("[PASS] shared_coordinator_consecutive_prefill_flush_and_eviction")


if __name__ == "__main__":
    for _args in [
        (16, 32, torch.float32, False, False),
        (16, 32, torch.bfloat16, True, False),
        (16, 16, torch.float32, True, True),
    ]:
        test_multilayer_fused_vs_recoverssm_parity(*_args)
    test_multilayer_npugraph_capture_and_replay()
    test_shared_coordinator_consecutive_prefill_flush_and_eviction()
    print("ALL 5 MULTI-LAYER + NPUGRAPH + LIFECYCLE TESTS PASSED!")
