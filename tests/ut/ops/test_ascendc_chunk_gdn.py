# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests: no NPU allocation or kernel launch."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.models.qwen4_exp.gdn import NextGDNPrefill, bind_fused_gdn_prefill
from vllm_ascend.ops.chunk_gdn import is_supported, prepare_workspace


class TensorMetadata:
    def __init__(self, shape, dtype=torch.bfloat16, strides=None):
        self.shape, self.dtype, self._strides = shape, dtype, strides
        self.device = NS(type="npu")

    def stride(self):
        result, size = [], 1
        for n in reversed(self.shape):
            result.append(size)
            size *= max(n, 1)
        return self._strides or tuple(reversed(result))

    def is_contiguous(self):
        return self._strides is None


def inputs(ends=(0, 65)):
    t, n = ends[-1], len(ends) - 1
    xs = [TensorMetadata((1, t, h, 128)) for h in (8, 8, 24)]
    xs += [TensorMetadata((1, t, 24), dt) for dt in (torch.float32, torch.bfloat16)]
    xs += [TensorMetadata((n, 24, 128, 128), torch.float32)]
    return xs, NS(cu_seqlens_host=ends)


@pytest.mark.parametrize(
    "ends,ok",
    [
        ((0, 0, 0), True),
        ((0, 63, 127, 192), True),
        ((0, 8192), True),
        ((0, 8193), False),
        (tuple(range(130)), False),
        ((0, 65, 32), False),
        ((1, 65), False),
    ],
)
def test_boundaries(ends, ok):
    xs, meta = inputs(ends)
    assert is_supported(*xs, 128**-0.5, meta)[0] == ok


@pytest.mark.parametrize("kind", ["dtype", "shape", "stride", "state", "pcp", "scale", "device"])
def test_fallback(kind):
    xs, meta = inputs()
    scale = 128**-0.5
    if kind == "dtype":
        xs[4].dtype = torch.float32
    if kind == "shape":
        xs[2].shape = (1, 65, 8, 128)
    if kind == "stride":
        xs[0]._strides = (65 * 2048, 2048, 256, 2)
    if kind == "state":
        xs[5]._strides = (393216, 16384, 1, 128)
    if kind == "pcp":
        meta.head_sharded_pcp = True
    if kind == "scale":
        scale = 1.0
    if kind == "device":
        xs[0].device = NS(type="cpu")
    assert not is_supported(*xs, scale, meta)[0]


@pytest.mark.parametrize("mode", ["eager", "graph", "decode", "spec_decode", "checkpoint", "pcp"])
def test_routing(mode):
    layer = NS(
        prefix="gdn",
        model_config=NS(enforce_eager=mode != "graph"),
        _ascend_internal_checkpoint_enabled=mode == "checkpoint",
    )
    meta = NS(num_decodes=int(mode == "decode"), num_spec_decodes=int(mode == "spec_decode"))
    assert NextGDNPrefill(True).can_run(layer, {"gdn": meta}, object() if mode == "pcp" else None) == (mode == "eager")


@pytest.mark.parametrize("enabled", [True, False])
def test_binding_and_norm_fallback(enabled):
    import vllm_ascend.models.qwen4_exp.gdn as module

    layer = NS(
        num_k_heads=16,
        num_v_heads=48,
        tp_size=2,
        head_k_dim=128,
        head_v_dim=128,
        norm=NS(eps=1e-6, norm_before_gate=True, group_size=None, activation="sigmoid", weight="w"),
    )
    cfg = NS(backend="ascendc" if enabled else "auto", fuse_norm=True)
    vcfg = NS(
        model_config=NS(enforce_eager=True), parallel_config=NS(prefill_context_parallel_size=1, use_ubatching=False)
    )
    with patch.object(module, "get_current_hardware_profile") as hw:
        hw.return_value.supports.return_value = True
        bind_fused_gdn_prefill([NS(linear_attn=layer), NS()], cfg, vcfg)
    if not enabled:
        assert not hasattr(layer, "_prefill_adapter")
        return
    xs = [NS(shape=(1, 65, 8, 128))] * 6
    with (
        patch.object(module, "is_supported", return_value=(True, "supported")),
        patch.object(module, "fused_prefill", return_value=("o", "s")) as launch,
    ):
        for activation, fused in [("sigmoid", True), ("swish", False)]:
            layer.norm.activation = activation
            assert layer._prefill_adapter.try_prefill(layer, *xs, "meta", "o", "z") == ("o", "s", fused)
            assert launch.call_args.kwargs["weight"] == ("w" if fused else None)
        launch.side_effect = RuntimeError("launch failed")
        with pytest.raises(RuntimeError, match="launch failed"):
            layer._prefill_adapter.try_prefill(layer, *xs, "meta", "o", "z")


def test_workspace_key_is_stream_and_manager_scoped():
    import vllm.v1.worker.workspace as module

    manager = Mock()
    with (
        patch.object(module, "current_workspace_manager", return_value=manager),
        patch.object(torch, "npu", create=True) as npu,
    ):
        npu.current_stream.return_value.stream_id = 7
        prepare_workspace("npu:0")
        first = manager.get_persistent_resource.call_args.args[0]
        npu.current_stream.return_value.stream_id = 8
        prepare_workspace("npu:0")
        assert first != manager.get_persistent_resource.call_args.args[0]
        manager.get_persistent_resource.side_effect = AssertionError("locked")
        with pytest.raises(AssertionError, match="locked"):
            prepare_workspace("npu:0")


@pytest.mark.parametrize(
    "case",
    [
        "full",
        "empty_sequence",
        "padded",
        "dry_run",
        "decode",
        "spec",
        "graph",
        "pcp",
        "checkpoint",
        "bad_bounds",
        "missing_bounds",
        "empty",
    ],
)
def test_output_initialization_contract(case):
    layer = NS(
        prefix="gdn",
        model_config=NS(enforce_eager=case != "graph"),
        _ascend_internal_checkpoint_enabled=case == "checkpoint",
    )
    meta = NS(
        num_decodes=int(case == "decode"),
        num_spec_decodes=int(case == "spec"),
        num_actual_tokens=64,
        num_prefills=1,
        cu_seqlens_host=(0, 64),
    )
    tokens = 65 if case == "padded" else 64
    if case == "empty_sequence":
        meta.cu_seqlens_host = (0, 0, 64)
    if case == "bad_bounds":
        meta.cu_seqlens_host = (0, 65, 64)
    if case == "missing_bounds":
        meta.cu_seqlens_host = None
    if case == "empty":
        tokens = meta.num_actual_tokens = 0
        meta.cu_seqlens_host = (0, 0)
    metadata = None if case == "dry_run" else {"gdn": meta}
    assert NextGDNPrefill(True).can_skip_output_zero(layer, metadata, object() if case == "pcp" else None, tokens) == (
        case in ["full", "empty_sequence"]
    )
