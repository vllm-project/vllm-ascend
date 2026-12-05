# SPDX-License-Identifier: Apache-2.0
import ctypes
from dataclasses import dataclass, fields, replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from tests.ut.models.test_qwen4_exp_cache_config import _allocate_mrv2_kv_cache, _groups
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, _merge_legacy_layouts
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.models.qwen4_exp import gbsa, qsa
from vllm_ascend.models.qwen4_exp.cache_config import QSAMXFP8Spec, get_qwen4_exp_kv_cache_config
from vllm_ascend.worker.v2 import attn_utils as attn_utils_v2


@pytest.mark.parametrize("head_dim", [192, 256])
def test_mxfp8_scale_regions_and_views(monkeypatch, head_dim):
    groups = _groups()
    source = groups[0].kv_cache_spec
    args = {f.name: getattr(source, f.name) for f in fields(source)}
    args.update(
        dtype=torch.float8_e4m3fn,
        head_size=head_dim,
        head_size_v=head_dim,
        num_head_slots=2,
        state_content_bytes=head_dim + head_dim // 32,
    )
    groups[0].kv_cache_spec = QSAMXFP8Spec(**args)
    if head_dim == 256:
        # SSM fits a whole K/V pair but not one dense V manager page.
        groups[3].kv_cache_spec = replace(groups[3].kv_cache_spec, shapes=((64, 4), (384, 128)))
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
    )
    raw, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    for name in groups[0].layer_names:
        k, v, ks, vs = caches[name]
        assert k.dtype == v.dtype == torch.float8_e4m3fn
        assert ks.shape == (6, 128, 1, head_dim // 32)
        assert vs.shape == (6, 2, 1, head_dim * 2)
        assert ks.is_contiguous() and vs.is_contiguous()
        assert k.stride(0) == v.stride(0) >= 2 * k[0].numel()
        assert v.data_ptr() == k.data_ptr() + k[0].numel()
        assert ks.data_ptr() >= v[-1].data_ptr() + v[-1].numel()
        assert vs.data_ptr() >= ks.data_ptr() + ks.numel()
        ks.fill_(123)
        vs.fill_(125)
        assert torch.all(ks == 123) and torch.all(vs == 125)
    name = groups[0].layer_names[0]
    _, receiver, _ = _allocate_mrv2_kv_cache(config, monkeypatch)
    conv, ssm = receiver["model.layers.0.linear_attn"]
    conv[0].fill_(7)
    ssm[0].fill_(9)
    # Transfer manager block 0 to block 2, each containing two kernel pages.
    for tag, (src, dst) in enumerate(zip(caches[name], receiver[name], strict=True), start=1):
        shape = MooncakeBaseConnectorWorker._get_transfer_block_shape(groups[0].kv_cache_spec, src)
        page_bytes = src[0].numel() * src.element_size()
        assert shape[0] == 1
        stride = src.stride(0) * src.element_size()
        dense = stride == page_bytes
        local_parts: list[np.ndarray] = []
        remote_parts: list[np.ndarray] = []
        lengths_parts: list[np.ndarray] = []
        MooncakePullRecvingThread._append_block_transfer_addresses(
            MooncakePullRecvingThread._prepare_block_transfer_ranges([4, 5], [0, 1], coalesce=dense),
            dst.data_ptr(),
            src.data_ptr(),
            dst.stride(0) * dst.element_size(),
            stride,
            page_bytes,
            local_parts,
            remote_parts,
            lengths_parts,
        )
        local = np.concatenate(local_parts).tolist()
        remote = np.concatenate(remote_parts).tolist()
        lengths = np.concatenate(lengths_parts).tolist()
        assert local == [dst[i].data_ptr() for i in ([4] if dense else [4, 5])]
        assert remote == [src[i].data_ptr() for i in ([0] if dense else [0, 1])]
        assert lengths == ([2 * page_bytes] if dense else [page_bytes, page_bytes])
        src[:2].view(torch.uint8).fill_(tag)
        for dst_addr, src_addr, length in zip(local, remote, lengths, strict=True):
            ctypes.memmove(dst_addr, src_addr, length)
        assert torch.all(dst[4:6].view(torch.uint8) == tag)
    assert torch.all(conv[0] == 7) and torch.all(ssm[0] == 9)
    assert layout.region("qsa_k_scale").page_size_bytes == 256 * head_dim // 32


def test_prefill_union_uses_only_connector_cache_pages(monkeypatch):
    groups = _groups()
    main = groups[0].kv_cache_spec
    args = {field.name: getattr(main, field.name) for field in fields(main)}
    args.update(
        dtype=torch.float8_e4m3fn,
        head_size=256,
        head_size_v=256,
        num_head_slots=2,
        state_content_bytes=264,
    )
    groups[0].kv_cache_spec = QSAMXFP8Spec(**args)
    groups[2].kv_cache_spec = replace(groups[2].kv_cache_spec, dtype=torch.uint8, head_size=132)
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        groups,
        10**9,
    )
    modules: dict[str, Any] = {}
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch, forward_context=modules)
    for name in groups[0].layer_names:
        assert len(caches[name]) == 4
        assert not hasattr(modules[name], "producer_kv")
    for name in groups[2].layer_names:
        keys, scales = caches[name]
        assert keys.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32
        assert keys.shape[:-1] == scales.shape[:-1]
        assert keys.is_contiguous() and scales.is_contiguous()
        assert scales.data_ptr() == keys.data_ptr() + keys.numel()
        assert not hasattr(modules[name], "producer_keys")
    assert {region.name for region in layout.regions}.isdisjoint({"producer_index", "producer_kv"})


def test_missing_static_v_scale_is_rejected(monkeypatch):
    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "process_weights_after_loading", lambda self: None)
    owner = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(owner)
    owner.kv_cache_dtype = "mxfp8"
    owner._qsa_model_dtype = torch.bfloat16
    owner.attn = torch.nn.Module()
    owner.attn.register_parameter(
        "v_cache_scale", torch.nn.Parameter(torch.full((256,), 255, dtype=torch.uint8), requires_grad=False)
    )
    with pytest.raises(ValueError, match="static E8M0"):
        owner.process_weights_after_loading()
    owner.attn.v_cache_scale.data.fill_(127)
    owner.attn.v_cache_scale.data[:2] = torch.tensor([0, 126], dtype=torch.uint8)
    owner.process_weights_after_loading()
    expected = torch.ones(256, dtype=torch.bfloat16)
    expected[1] = 2
    torch.testing.assert_close(owner.v_cache_scale_reciprocal, expected)
    owner.num_kv_heads, owner.head_dim = 1, 256
    caches = (
        torch.empty(2, 128, 1, 256),
        torch.empty(2, 128, 1, 256),
        torch.empty(2, 128, 1, 8, dtype=torch.uint8),
        torch.empty(2, 2, 1, 512, dtype=torch.uint8),
    )
    owner.bind_kv_cache(caches)
    scale_bytes = torch.full((256,), 127, dtype=torch.uint8)
    scale_bytes[1] = 126
    torch.testing.assert_close(caches[3], scale_bytes.repeat_interleave(2).expand_as(caches[3]))


@pytest.mark.parametrize("dim", [192, 256])
def test_gbsa_reassigned_page_restores_channel_scales(dim):
    from vllm_ascend.attention.attention_c8_mxfp import fill_mxfp_v_scale_cache
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.utils import C8KVBlockZeroer

    owner = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(owner)
    owner.head_dim, owner.num_kv_heads, owner.kv_cache_dtype = dim, 1, "mxfp8"
    owner.attn = torch.nn.Module()
    owner.attn.v_cache_scale = (torch.arange(dim) % 64 + 80).byte()
    cache = torch.empty(6, 2, 1, dim * 2, dtype=torch.uint8)
    owner.bind_kv_cache((None, None, None, cache))
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(num_blocks=3),
        compilation_config=SimpleNamespace(static_forward_context={"gbsa": owner}),
    )
    NPUModelRunner._fill_c8_mxfp_v_scale_caches(cast(Any, runner))
    expected = cache.clone()
    cache.zero_()
    expected[:2].zero_()
    expected[4:].zero_()
    C8KVBlockZeroer(None, runner._c8_mxfp_v_scale_caches, fill_mxfp_v_scale_cache).zero_block_ids([1])
    assert torch.equal(cache, expected)


def test_mxfp8_operator_attributes(monkeypatch):
    calls: list[dict[str, Any]] = []

    def record_metadata(*a: Any, **kw: Any) -> torch.Tensor:
        calls.append(kw)
        return torch.empty(0)

    def record_attention(*a: Any, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(kw)
        return torch.zeros(1, 12, 256, dtype=torch.bfloat16), torch.empty(0)

    monkeypatch.setattr(
        gbsa,
        "prepare_qsa_gbsa_inputs",
        lambda *args: (
            torch.zeros(1, 1, 1, dtype=torch.int32),
            torch.ones(1, 1, dtype=torch.int32),
            torch.tensor([4]),
            torch.tensor([0, 1]),
            args[4],
        ),
    )
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", record_metadata)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", record_attention)
    q = torch.empty(1, 12, 256, dtype=torch.float8_e4m3fn)
    k = torch.empty(2, 128, 1, 256, dtype=torch.float8_e4m3fn)
    qs = torch.empty(1, 12, 4, 2, dtype=torch.float8_e8m0fnu)
    ks = torch.empty(2, 128, 1, 4, 2, dtype=torch.float8_e8m0fnu)
    vs = torch.empty(2, 2, 1, 256, 2, dtype=torch.float8_e8m0fnu)
    gbsa.qsa_gbsa_attention(
        q,
        k,
        k,
        torch.zeros(1, 515, dtype=torch.int32),
        torch.tensor([[0, 1]]),
        torch.tensor([0]),
        torch.tensor([3]),
        torch.tensor([4]),
        torch.empty(1, 12, 256, dtype=torch.bfloat16),
        q_scale=qs,
        k_scale=ks,
        v_scale=vs,
    )
    assert all(c["quant_mode"] == 6 and c["mask_mode"] == 1 for c in calls)
    assert all(c["residual_block_mode"] == 1 for c in calls)
    assert calls[1]["attention_out_dtype"] == torch.bfloat16
    assert calls[1]["k_dequant_scale"] is ks


@pytest.mark.parametrize(
    ("prefix", "initial_scale", "packed_prepare"),
    [("model.layers.3.self_attn", 255, False), ("mtp.layers.48.self_attn", 127, True)],
)
def test_owner_keeps_indexer_bf16_without_mutating_config(monkeypatch, prefix, initial_scale, packed_prepare):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp8"),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
    )
    seen = []
    monkeypatch.setattr(qsa.upstream_qsa, "qsa_kv_cache_dtype", lambda cache, prefix: cache.cache_dtype)

    def construct(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.use_fused_qsa_prepare = packed_prepare
        seen.append(kwargs["vllm_config"].cache_config.cache_dtype)
        self.indexer = SimpleNamespace(raw_key_cache=SimpleNamespace(), compressed_key_cache=SimpleNamespace())
        self.num_kv_heads, self.head_dim = 1, 256
        self.impl = SimpleNamespace(kv_cache_dtype="auto")

    monkeypatch.setattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "__init__", construct)
    owner = qsa.AscendQwen4ExpQSAAttention(
        vllm_config=config, config=SimpleNamespace(head_dim=256), layer_id=3, prefix=prefix
    )
    assert torch.all(owner.attn.v_cache_scale == initial_scale)
    assert seen == ["auto"] and config.cache_config.cache_dtype == "mxfp8"
    config.cache_config.block_size = 3200
    assert owner.indexer.raw_key_cache.cache_config.block_size == 3200
    assert owner.indexer.compressed_key_cache.cache_config.block_size == 3200
    assert owner.impl.kv_cache_dtype == "mxfp8"
    assert "attn.v_cache_scale" in dict(owner.named_parameters())
    assert owner.use_fused_qsa_prepare is packed_prepare


def test_fp8_cache_write_copies_encoded_bytes(monkeypatch):
    seen = []
    monkeypatch.setattr(qsa, "qsa_store_cache_rows", lambda cache, slots, rows: seen.append((cache, rows)))
    cache = torch.empty(2, 128, 1, 256, dtype=torch.float8_e4m3fn)
    rows = torch.ones(2, 1, 256).to(torch.float8_e4m3fn)
    qsa._store_qsa_cache_rows(cache, torch.tensor([0, 1]), rows)
    assert seen[0][0].dtype == seen[0][1].dtype == torch.uint8
    assert seen[0][0].data_ptr() == cache.data_ptr()
    assert torch.equal(seen[0][1], rows.view(torch.uint8))


@pytest.mark.parametrize(
    ("requests", "tokens", "history", "fits"),
    [
        (1, 32, 0, False),
        (3, 1024, 4096, True),
        (3, 1024, 4097, False),
        (2, 8191, 139264, False),
        (2, 8192, 139264, True),
        (2, 8192, 139265, False),
        (3, 8192, 139264, False),
        (2, 40000, 160000, True),
    ],
)
def test_dense_union_page_budget(requests, tokens, history, fits):
    from vllm_ascend.models.qwen4_exp.union_layout import fits_dense_page_budget

    assert fits_dense_page_budget(requests, tokens, history) is fits


def test_mixed_mxfp8_skip_layer_descriptors_zeroer_and_reuse_guard(monkeypatch):
    from unittest.mock import patch

    import vllm_ascend.worker.v2.model_runner as model_runner_mod
    import vllm_ascend.worker.v2.utils as v2_utils_mod
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.utils import AscendV2KVBlockZeroer, C8KVBlockZeroer

    groups = _groups()
    bf16_spec = groups[0].kv_cache_spec
    mx_args = {f.name: getattr(bf16_spec, f.name) for f in fields(bf16_spec)}
    mx_args.update(
        dtype=torch.float8_e4m3fn,
        head_size=256,
        head_size_v=256,
        num_head_slots=2,
        state_content_bytes=264,
    )
    mx_spec = QSAMXFP8Spec(**mx_args)
    main_layers = groups[0].layer_names
    mixed_groups = [
        KVCacheGroupSpec([main_layers[0], main_layers[2]], mx_spec),
        KVCacheGroupSpec([main_layers[1]], bf16_spec),
        *groups[1:],
    ]
    config = get_qwen4_exp_kv_cache_config(
        SimpleNamespace(cache_config=SimpleNamespace(num_gpu_blocks_override=3, prefix_cache_retention_interval=None)),
        mixed_groups,
        10**9,
    )
    assert config is not None
    _, caches, layout = _allocate_mrv2_kv_cache(config, monkeypatch)
    mx_tensors = [t for t in config.kv_cache_tensors if set(t.layers) <= {main_layers[0], main_layers[2]}]
    assert [t.layers for t in mx_tensors] == [[main_layers[0]], [main_layers[2]]]
    # This BF16 layer has narrower heads and fits the target page stride.
    assert not layout.private_qsa_regions
    key_offset = layout.region("r0").offset
    assert mx_tensors[0].offset == key_offset
    assert mx_tensors[1].offset == key_offset + 2 * layout.slot_backing_size

    monkeypatch.setattr(attn_utils_v2, "get_layerwise_reuse_layout", lambda *_: object())
    with pytest.raises(ValueError, match="layerwise cache reuse"):
        _allocate_mrv2_kv_cache(config, monkeypatch)
    monkeypatch.setattr(attn_utils_v2, "get_layerwise_reuse_layout", lambda *_: None)

    @dataclass
    class _GroupStub:
        layer_names: list[str]
        kv_cache_spec: Any
        kv_cache_group_id: int = 0

    recorded_contexts: list[dict[str, Any]] = []
    with patch.object(
        v2_utils_mod,
        "KVBlockZeroer",
        side_effect=lambda *_, **kw: recorded_contexts.append(kw["static_forward_context"]),
    ):
        group_stub = _GroupStub(layer_names=[main_layers[0]], kv_cache_spec=mx_spec)
        layer_stub = SimpleNamespace(kv_cache=caches[main_layers[0]], kv_cache_dtype="mxfp8")
        AscendV2KVBlockZeroer(
            torch.device("cpu"),
            attn_groups_iter=cast(Any, [group_stub]),
            kernel_block_sizes=[128],
            static_forward_context={main_layers[0]: layer_stub},
            num_blocks=3,
            cache_dtype="auto",
        )
    assert len(recorded_contexts) == 3

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    runner.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="auto"))
    runner.cache_config = SimpleNamespace(cache_dtype="auto")
    runner.attn_groups = []
    runner.kernel_block_sizes = [128]
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.kv_cache_config = SimpleNamespace(num_blocks=3)
    runner._c8_mxfp_v_scale_caches = [(torch.ones(256, dtype=torch.uint8), caches[main_layers[0]][3], 2)]
    with patch.object(model_runner_mod, "AscendV2KVBlockZeroer"):
        runner._init_kv_zero_meta()
    assert isinstance(runner.kv_block_zeroer, C8KVBlockZeroer)

@pytest.mark.parametrize(
    ("role", "child", "enabled"),
    [("kv_producer", None, True), ("kv_consumer", None, False), ("kv_both", None, False),
     ("kv_both", "kv_producer", True), ("kv_producer", "kv_consumer", False)],
)
def test_prefill_union_follows_effective_role_after_spec_merge(role, child, enabled):
    from vllm.config.kv_transfer import KVTransferConfig

    transfer = KVTransferConfig(
        kv_connector="MultiConnector" if child else "MooncakeConnector",
        kv_role=role,
        kv_connector_extra_config={"connectors": [{"kv_role": child}]} if child else {},
    )
    spec = QSAMXFP8Spec(block_size=3072, num_kv_heads=1, head_size=256, dtype=torch.float8_e4m3fn)
    builder = qsa.AscendQSAMetadataBuilder.__new__(qsa.AscendQSAMetadataBuilder)
    builder.kv_cache_spec = _merge_legacy_layouts([spec, spec])
    builder.vllm_config = SimpleNamespace(kv_transfer_config=transfer)
    assert builder.uses_prefill_union() is enabled
    assert builder.needs_host_block_rows(128) is enabled
    assert not builder.supports_update_block_table


def test_mxfp8_layer_config_preserves_scale_storage():
    if not hasattr(qsa.upstream_qsa.Qwen4ExpQSAAttention, "get_kv_cache_config"):
        pytest.skip("vLLM 0.34 uses the spec-only API")
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.num_kv_heads = 1
    layer.head_dim = 256
    layer.kv_cache_dtype = "mxfp8"
    layer.kv_cache_torch_dtype = torch.float8_e4m3fn
    config = SimpleNamespace(cache_config=SimpleNamespace(block_size=1792))
    layout = layer.get_kv_cache_config(config)
    assert isinstance(layout.spec, QSAMXFP8Spec)
    assert layout.spec.page_size_bytes == 1792 * 2 * (256 + 8)
