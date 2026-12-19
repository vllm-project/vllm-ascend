# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JitWarmupRegistry integration tests for single-JITImpl GDN RecoverSSM TileLang kernels."""

from __future__ import annotations

import importlib
import sys
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_worker, make_registry
from vllm_ascend.ops.tilelang import gdn_recoverssm as pkg
from vllm_ascend.ops.tilelang.gdn_recoverssm import GDNRecoverSSMContract, resolve_tilelang_ops
from vllm_ascend.ops.tilelang.gdn_recoverssm._jit import _GDNTileLangJitKernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import (
    GenericCommitJitKernel,
    PlanJitKernel,
    StateCommitJitKernel,
    _default_commit_kernels,
)
from vllm_ascend.ops.tilelang.gdn_recoverssm.compact import CompactJitKernel
from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import (
    ChunkedVerifyJitKernel,
    _default_chunked_kernel,
)

kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")

_WARMUP_KW = dict(
    a_log_dtype=torch.float32,
    dt_bias_dtype=torch.bfloat16,
    checkpoint_stride=(8 * 16384, 16384, 128, 1),
    replay_stride=(8 * 4 * 257, 4 * 257, 257, 1),
    conv_dtype=torch.bfloat16,
    conv_channels=2048,
    conv_history_len=3,
    conv_shared_dim_stride=1,
    num_layers=4,
    capacity=16,
    align=False,
)


@pytest.fixture
def npu_warmup_env(monkeypatch):
    # A preceding real lowering test can leave cached JITImpl instances.
    # Clear those before installing the mock compiler as well as on teardown.
    _default_chunked_kernel.cache_clear()
    _default_commit_kernels.cache_clear()
    compiler = MagicMock()

    def build_jit(self):
        jit = MagicMock()
        jit._kernel_cache = {}
        jit.compile = compiler

        # Use the real capture guard to reject a runtime key missing from warmup.
        def parse_args(*args, key):
            layout = tuple((a.dtype, a.stride()) if hasattr(a, "stride") else type(a) for a in args)
            return (key, layout), {}

        def launch(*args, **kwargs):
            signature, _ = parse_args(*args, **kwargs)
            if signature not in jit._kernel_cache:
                jit._kernel_cache[signature] = jit.compile(*args, **kwargs)
            return jit._kernel_cache[signature](*args)

        jit.side_effect = launch
        jit.func.parse_args.side_effect = parse_args
        return jit

    monkeypatch.setattr(pkg, "HAS_TILELANG", True)
    for cls in (
        ChunkedVerifyJitKernel,
        PlanJitKernel,
        CompactJitKernel,
        StateCommitJitKernel,
    ):
        monkeypatch.setattr(cls, "_build_jit", build_jit)
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_device.return_value = 0
        npu.is_current_stream_capturing.return_value = False
        try:
            yield npu, compiler
        finally:
            # Do not leak mocked JIT instances into a later lowering test.
            _default_chunked_kernel.cache_clear()
            _default_commit_kernels.cache_clear()


def test_chunked_verify_and_dynamic_commit_reuse_warmed_kernels(npu_warmup_env):
    npu, compiler = npu_warmup_env
    kernels = resolve_tilelang_ops(
        GDNRecoverSSMContract(2, 8, "bfloat16", max_cube_blocks=24, max_vector_blocks=48),
    )
    assert _default_chunked_kernel(0) is not _default_chunked_kernel(1)
    assert _default_commit_kernels(0)[0] is not _default_commit_kernels(1)[0]
    worker = make_mock_worker()
    with patch.dict(sys.modules, {"tilelang": None}), worker.model_runner.jit_warmup_registry.activate():
        kernels.register_warmup(**_WARMUP_KW)

    with (
        patch.object(kw, "HAS_TRITON", False),
        patch.object(kw, "HAS_TILELANG", True),
        patch.object(kw, "_register_dcp_warmup"),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
    ):
        kw.kernel_warmup(worker)

    # Two chunked layouts, two plans, compact and state.
    assert compiler.call_count == 6
    compiler.reset_mock()

    # Preserve the real input layout and dispatch. Only the returned device and JIT are simulated.
    from vllm_ascend.ops.tilelang.gdn_recoverssm import verify

    prepare = verify.prepare

    def simulate_device(*args, **kwargs):
        _, cfg, views = prepare(*args, **kwargs)
        return SimpleNamespace(device=SimpleNamespace(type="npu"), numel=lambda: 1), cfg, views

    packed = torch.empty(1, 4, 12, 128, dtype=torch.bfloat16)
    q, k, v = packed.split((2, 2, 8), dim=2)
    unaligned_k = torch.empty(packed.numel() + 1, dtype=k.dtype)[1:].view_as(packed)[:, :, 2:4]
    gate = torch.empty(4, 8, dtype=torch.bfloat16)
    chunked = _default_chunked_kernel(0).kernel()
    args = (torch.zeros(8), gate, gate, torch.zeros(8, dtype=torch.bfloat16), q, k, v)
    kwargs = dict(
        checkpoint_state=torch.empty(4, 8, 128, 128, dtype=torch.bfloat16),
        replay_cache=torch.empty(4, 8, 4, 257),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        state_indices=torch.tensor([1], dtype=torch.int32),
        spec_query_len=4,
    )
    with patch.object(verify, "prepare", simulate_device):
        kernels.verify(*args, **kwargs)
        with pytest.raises(ValueError, match="Unsupported Chunked"):
            kernels.verify(*args[:5], unaligned_k, v, **kwargs)
    chunked.assert_called_once()

    # Changing live batch size should reuse the same plan kernel.
    plan = torch.zeros((6, 16), dtype=torch.int32)
    descriptors = kernels.prepare_commit(
        plan=plan,
        state_table=torch.zeros((2, 2, 4), dtype=torch.int64),
        conv_table=torch.zeros((4, 4), dtype=torch.int64),
        checkpoint=torch.zeros((4, 8, 128, 128), dtype=torch.bfloat16),
        replay=torch.zeros((4, 8, 4, 257), dtype=torch.float32),
        conv=torch.zeros((4, 2048, 6), dtype=torch.bfloat16),
        window=4,
        history=3,
        conv_dim_stride=1,
    )
    for batch, capturing in ((1, False), (5, True)):
        npu.is_current_stream_capturing.return_value = capturing
        kernels.commit(
            descriptors,
            torch.ones(batch, dtype=torch.int32),
            torch.ones(batch, dtype=torch.int32),
            torch.arange(batch + 1, dtype=torch.int32),
        )
    compiler.assert_not_called()


def test_registered_kernels_lower_with_dynamic_scalars(monkeypatch):
    tilelang = pytest.importorskip("tilelang")
    monkeypatch.setattr(pkg, "HAS_TILELANG", True)
    expected = {
        ChunkedVerifyJitKernel: ["rows", "pages"],
        PlanJitKernel: ["batch", "width", "table_stride0", "requests", "pages"],
        CompactJitKernel: ["batch", "pages"],
        StateCommitJitKernel: ["batch", "pages"],
        GenericCommitJitKernel: ["batch", "pages"],
    }

    # Lower one real registration per wrapper without launching anything on device.
    def lower_once(wrapper, jit_impl, args, kwargs):
        tail = expected.pop(type(wrapper), None)
        if tail is not None:
            func = jit_impl.get_tir(*args, **kwargs)
            assert [str(p.name) for p in func.params][-len(tail) :] == tail
            assert tilelang.lower(func, target="ascend").kernel_source

    monkeypatch.setattr(_GDNTileLangJitKernel, "launch", lower_once)
    registry = make_registry()
    with registry.activate():
        for contract in (GDNRecoverSSMContract(2, 8, "bfloat16"), GDNRecoverSSMContract(2, 8, "float32")):
            kernels = resolve_tilelang_ops(contract)
            kernels.register_warmup(**_WARMUP_KW)
    registry.warmup()
    assert not expected


@pytest.mark.parametrize("window", [2, 3, 4])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_qwen35_padded_cache_warms_actual_metadata_groups(npu_warmup_env, monkeypatch, window, align, tp):
    from vllm_ascend.attention import recoverssm_gdn as recovery
    from vllm_ascend.attention.gdn import _rearrange_decode_qkv
    from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMMetadataBuilder
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.ops.tilelang import gdn_recoverssm_adapter as provider
    from vllm_ascend.ops.tilelang.gdn_recoverssm import verify

    npu, compiler = npu_warmup_env
    ns = SimpleNamespace
    monkeypatch.setattr(provider, "HAS_TILELANG", True)
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(provider, "_tilelang_ops", lru_cache(provider._tilelang_ops.__wrapped__))
    monkeypatch.setattr(recovery, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(provider, "_triton_verify", MagicMock(side_effect=AssertionError("Triton Verify fallback")))
    monkeypatch.setattr(provider, "_triton_commit", MagicMock(side_effect=AssertionError("Triton Commit fallback")))

    hk, hv = 16 // tp, 32 // tp
    channels, pages, capacity = (2 * hk + hv) * 128, 4, 16
    hf = ns(
        model_type="qwen3_5_moe_text",
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    config = ns(
        model_config=ns(architecture="Qwen3_5MoeForConditionalGeneration", hf_text_config=hf, dtype=torch.bfloat16),
        cache_config=ns(
            use_replayssm=True,
            mamba_cache_dtype="bfloat16",
            mamba_ssm_cache_dtype="bfloat16",
            enable_prefix_caching=align,
        ),
        parallel_config=ns(tensor_parallel_size=tp),
        speculative_config=ns(method="mtp", num_speculative_tokens=window - 1),
        scheduler_config=ns(max_num_seqs=capacity),
        compilation_config=ns(static_forward_context={}),
    )
    assert provider.uses_tilelang_gdn_recovery(config)

    # Match the page-internal component layout of a padded hybrid allocation.
    conv_bytes = channels * (window + 2) * 2
    state_bytes = hv * 128 * 128 * 2
    replay_bytes = hv * window * 257 * 4
    page_bytes = ((conv_bytes + state_bytes + replay_bytes + 1023) // 1024) * 1024
    for name in ("gdn0", "gdn1", "gdn2"):
        raw = torch.empty((pages, page_bytes), dtype=torch.uint8)
        conv = raw.view(torch.bfloat16).as_strided(
            (pages, channels, window + 2), (page_bytes // 2, window + 2, 1), 0
        )
        checkpoint = raw.view(torch.bfloat16).as_strided(
            (pages, hv, 128, 128), (page_bytes // 2, 16384, 128, 1), conv_bytes // 2
        )
        replay = raw.view(torch.float32).as_strided(
            (pages, hv, window, 257), (page_bytes // 4, window * 257, 257, 1), (conv_bytes + state_bytes) // 4
        )
        config.compilation_config.static_forward_context[name] = ns(
            use_gdn_recoverssm=True,
            vllm_config=config,
            num_k_heads=16,
            tp_size=tp,
            A_log=torch.zeros(hv, dtype=torch.float32),
            dt_bias=torch.zeros(hv, dtype=torch.bfloat16),
            kv_cache=(conv, checkpoint, replay),
        )

    # One allocation group can be split into distinct metadata/Commit groups.
    # Warmup must use both real layer counts and the builder's effective block size.
    builders = []
    for names, block_size in ((["gdn0"], 1024), (["gdn1", "gdn2"], 2048)):
        builder = object.__new__(AscendGDNRecoverSSMMetadataBuilder)
        builder.layer_names = names
        builder.num_spec = window - 1
        builder.kv_cache_spec = ns(block_size=block_size)
        builder.vllm_config = config
        builder._context = None
        builders.append(builder)
    attn_groups = [[ns(metadata_builders=[b], get_metadata_builder=lambda i, b=b: b) for b in builders]]
    kv_cache_config = ns(kv_cache_groups=[ns(layer_names=["gdn0", "gdn1", "gdn2"], block_size=4096)])

    worker = make_mock_worker()
    with patch.dict(sys.modules, {"tilelang": None}), worker.model_runner.jit_warmup_registry.activate():
        recovery.prepare_gdn_recoverssm(config, kv_cache_config, attn_groups=attn_groups)
    with (
        patch.object(kw, "HAS_TRITON", False),
        patch.object(kw, "HAS_TILELANG", True),
        patch.object(kw, "_register_dcp_warmup"),
        patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
    ):
        kw.kernel_warmup(worker)
    # Two QKV layouts * two output-padding modes, two mapping keys per block
    # size (one if unaligned), and Compact + State Commit per group layer count.
    assert compiler.call_count == (12 if align else 10)
    compiler.reset_mock()

    prepare = verify.prepare

    def simulate_device(*args, **kwargs):
        _, cfg, views = prepare(*args, **kwargs)
        return ns(device=ns(type="npu"), numel=lambda: 1), cfg, views

    layer = config.compilation_config.static_forward_context["gdn0"]
    _, checkpoint, replay = layer.kv_cache
    batch = 2
    packed = torch.empty(1, batch * window, 2 * hk + hv, 128, dtype=torch.bfloat16)
    q, k, v = packed.split((hk, hk, hv), dim=2)
    gate = torch.empty(batch * window, hv, dtype=torch.bfloat16)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    offsets = torch.arange(batch + 1, dtype=torch.int32) * window
    npu.is_current_stream_capturing.return_value = True
    with patch.object(verify, "prepare", simulate_device):
        for qkv in ((q, k, v), tuple(t.contiguous() for t in (q, k, v))):
            for zero_output_padding in (False, True):
                provider.gdn_recoverssm_verify(
                    layer.A_log,
                    gate,
                    gate,
                    layer.dt_bias,
                    *qkv,
                    checkpoint_state=checkpoint,
                    replay_cache=replay,
                    query_start_loc=offsets,
                    state_indices=indices,
                    spec_query_len=window,
                    use_tilelang=provider.uses_tilelang_gdn_recovery(config),
                    zero_output_padding=zero_output_padding,
                )
        # The scheduler can produce one live token even with MTP configured.
        # Explicit packed strides are especially important for singleton T/HK.
        single_qkv = _rearrange_decode_qkv(
            torch.empty(1, channels, dtype=torch.bfloat16), hk * 128, hv * 128, 128, 128, allow_strided=True
        )
        provider.gdn_recoverssm_verify(
            layer.A_log,
            gate[:1],
            gate[:1],
            layer.dt_bias,
            *single_qkv,
            checkpoint_state=checkpoint,
            replay_cache=replay,
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            state_indices=indices[:1],
            spec_query_len=window,
            use_tilelang=True,
            zero_output_padding=True,
        )
    for builder in builders:
        context = builder._get_context()
        assert context.commit_layout is not None
        for mapping in (None, torch.tensor([1, 0], dtype=torch.int32)):
            context.commit(
                torch.tensor([window, 1], dtype=torch.int32),
                indices,
                offsets,
                request_indices=mapping,
                block_table=torch.ones((batch, 3), dtype=torch.int32) if align else None,
                num_computed_tokens=torch.zeros(batch, dtype=torch.int32) if align else None,
                mamba_block_size=builder.kv_cache_spec.block_size if align else None,
            )
    compiler.assert_not_called()
