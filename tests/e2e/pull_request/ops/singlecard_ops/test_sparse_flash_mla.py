# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.forward_context import override_forward_context

from tests.deepseek_v41_utils import pack_test_caches, small_op_attention
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl, pack_long_kv_int8
from vllm_ascend.core.kv_cache_compat import register_all_kvcache_specs
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.cache_config import DSV41_INT8_CACHE_DTYPE
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

PAGE, HEADS, DIM, WINDOW, TOPK = 128, 8, 512, 128, 512
GROUP_SIZE = 64
SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)


@pytest.fixture
def band_attention_case():
    if get_ascend_device_type() == AscendDeviceType.A5:
        pytest.skip("Continuous band visible-length replay requires the A2/A3 custom op")
    enable_custom_op()
    num_tokens, num_heads, head_dim, block_size = 2, 16, 512, 128
    band_mask_mode = 4
    query = torch.zeros((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device="npu")
    kv = torch.ones((1, block_size, 1, head_dim), dtype=torch.bfloat16, device="npu")
    starts = torch.tensor([0, num_tokens], dtype=torch.int32, device="npu")
    lengths = torch.tensor([num_tokens], dtype=torch.int32, device="npu")
    visible = torch.ones((num_tokens, 1), dtype=torch.int32, device="npu")
    metadata = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
        num_heads,
        1,
        head_dim,
        cu_seqlens_q=starts,
        seqused_ori_kv=lengths,
        batch_size=1,
        max_seqlen_q=num_tokens,
        max_seqlen_ori_kv=num_tokens,
        ori_mask_mode=band_mask_mode,
        ori_win_left=block_size - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=False,
    )
    kwargs = dict(
        ori_kv=kv,
        ori_block_table=torch.tensor([[0]], dtype=torch.int32, device="npu"),
        cu_seqlens_q=starts,
        seqused_ori_kv=lengths,
        sinks=torch.zeros(num_heads, dtype=torch.float32, device="npu"),
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
        ori_mask_mode=band_mask_mode,
        ori_win_left=block_size - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    return query, visible, kwargs


def test_band_visible_lengths_require_one_row_per_query(band_attention_case):
    query, visible, kwargs = band_attention_case
    output, _ = torch.ops._C_ascend.npu_sparse_flash_mla(query, ori_topk_length=visible, **kwargs)
    torch.npu.synchronize()
    assert output.shape == query.shape
    assert torch.isfinite(output).all()
    # Zero queries give equal weight to each visible KV row and the zero
    # attention sink. A one-row replay window must yield 1 / (1 + 1), even
    # for the second query; ignoring visible lengths would yield 2 / 3 there.
    torch.testing.assert_close(output, torch.full_like(output, 0.5))

    with pytest.raises(RuntimeError, match="TND band ori_topk_length shape must be"):
        torch.ops._C_ascend.npu_sparse_flash_mla(query, ori_topk_length=visible[:1], **kwargs)
        torch.npu.synchronize()


@pytest.mark.parametrize("mode", [-1, 0, 2, (1 << 32) + 1])
def test_int8_kv_rejects_invalid_topk_value_mode(band_attention_case, mode):
    query, visible, kwargs = band_attention_case
    with pytest.raises(RuntimeError, match="Topk_value_mode must be 1"):
        torch.ops._C_ascend.npu_sparse_flash_mla_int8_kv(query, ori_topk_length=visible, topk_value_mode=mode, **kwargs)
        torch.npu.synchronize()


def _page_view(data, stride_bytes):
    n, rows, width = data.shape
    stride = stride_bytes // data.element_size()
    backing = torch.empty(n, stride, dtype=data.dtype)
    backing[:, : rows * width].copy_(data.reshape(n, -1))
    return backing.npu().as_strided((n, rows, 1, width), (stride, width, width, 1))


def _npu_indices(x):
    return x.to(torch.int32).npu()


def test_first_sparse_flash_mla_plan_after_determinism_change():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("Exercises the A2/A3 Sparse Flash MLA schedule")
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")

    # Prepare all tensors first. An intervening NPU op could apply the new level
    # before the metadata workspace query, hiding a stale first plan.
    inputs = dict(
        cu_seqlens_q=_npu_indices(torch.tensor([0, 1])),
        seqused_ori_kv=_npu_indices(torch.tensor([4096])),
        seqused_cmp_kv=_npu_indices(torch.tensor([1024])),
        cmp_residual_kv=_npu_indices(torch.tensor([0])),
        batch_size=1,
        max_seqlen_q=1,
        max_seqlen_ori_kv=4096,
        max_seqlen_cmp_kv=1024,
        cmp_topk=1024,
        cmp_ratio=4,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=WINDOW - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
    )

    def plan():
        metadata = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(16, 1, DIM, **inputs)
        # Each FA core record starts with its enable flag. Unused fields may be unwritten.
        record_size = 9
        return metadata.cpu()[: 3 * record_size : record_size]

    previous = torch.npu._get_deterministic_level()
    try:
        torch.npu.set_deterministic_level(0)
        torch.ones(1, device="npu")
        default = plan()
        torch.npu.set_deterministic_level(3)
        first = plan()
        torch.ones(1, device="npu")
        warmed = plan()
        torch.npu.set_deterministic_level(0)
        restored = plan()
    finally:
        torch.npu.set_deterministic_level(previous)
        torch.ones(1, device="npu")

    assert not torch.equal(default, warmed), "The input must distinguish the two schedules"
    assert torch.equal(first, warmed)
    assert torch.equal(restored, default)


def _sample_indices(batch, q, length, ratio, generator):
    selected = []
    for _ in range(batch):
        for j in range(q):
            visible = (length - q + j + 1) // ratio
            # Always include the most recent visible row. Other rows are distinct.
            prev = torch.randperm(visible - 1, dtype=torch.int32, generator=generator)[: TOPK - 1].sort().values
            selected.append(torch.cat((prev, torch.tensor([visible - 1], dtype=torch.int32))))
    return torch.stack(selected).unsqueeze(1).npu()


def _pack_g64_reference_rows(data):
    chunks = data.float().reshape(-1, DIM // GROUP_SIZE, GROUP_SIZE)
    scales = chunks.abs().amax(-1) / 127
    codes = (chunks / torch.where(scales == 0, 1, scales).unsqueeze(-1)).round().to(torch.int8)
    return torch.cat((codes.flatten(1), scales.view(torch.int8)), dim=-1).view(*data.shape[:-1], 544)


def _dequantize_g64_reference(packed):
    """Decode signed codes and one FP32 scale per group into BF16 KV on CPU."""
    codes = packed[..., :DIM].unflatten(-1, (DIM // GROUP_SIZE, GROUP_SIZE))
    scales = packed[..., DIM:].contiguous().view(torch.float32)
    return (codes.float() * scales.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def _make_int8_kv_reference_chain(batch, q, length):
    """Build the packed and separate G64 cache paths and an independent CPU reference."""
    generator = torch.Generator().manual_seed(93)
    op = torch.ops._C_ascend
    tokens = batch * q
    npages = math.ceil(length / PAGE)
    # Only the final window plus the current chunk needs live SWA storage.
    ring = math.ceil((WINDOW + q - 1) / PAGE) + 1
    swa_table = _npu_indices(torch.arange(npages)[None, :] % ring + torch.arange(batch)[:, None] * ring)
    long_table = torch.randperm(batch * npages, dtype=torch.int32, generator=generator).view(batch, npages)
    device_table = _npu_indices(long_table)
    positions = torch.arange(length - q, length).repeat(batch)
    request = torch.arange(tokens)[:, None] // q
    sources, layers = {}, {}
    for ratio in (1, 2):
        cmp_len = length // ratio
        kwargs = dict(
            cu_seqlens_q=_npu_indices(torch.arange(batch + 1) * q),
            seqused_ori_kv=_npu_indices(torch.full((batch,), length)),
            seqused_cmp_kv=_npu_indices(torch.full((batch,), cmp_len)),
            cmp_residual_kv=_npu_indices(torch.full((batch,), length % 2)) if ratio == 2 else None,
            cmp_ratio=ratio,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=WINDOW - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
        )
        meta = op.npu_sparse_flash_mla_metadata(
            HEADS,
            1,
            DIM,
            batch_size=batch,
            max_seqlen_q=q,
            max_seqlen_ori_kv=length,
            max_seqlen_cmp_kv=cmp_len,
            cmp_topk=TOPK,
            has_ori_kv=True,
            has_cmp_kv=True,
            **kwargs,
        )
        sources[ratio] = dict(
            kwargs, metadata=meta, ori_block_table=swa_table, cmp_block_table=device_table, softmax_scale=DIM**-0.5
        )

    caches = {}
    for layer in range(2, 40):
        ratio = 2 if layer < 20 else 1
        if layer in SOURCES:
            owner = layer
            physical_rows = PAGE // ratio
            prior = torch.randn(batch * npages, physical_rows, DIM, dtype=torch.bfloat16, generator=generator)
            rows = positions // ratio
            coords = torch.stack((long_table[request[:, 0], rows // physical_rows], rows % physical_rows), dim=1)
            if ratio == 2:
                coords[positions % 2 == 0] = -1
            slots = _npu_indices(coords)
            latent = torch.randn(tokens, DIM, dtype=torch.bfloat16, generator=generator).npu()
            caches[owner] = (_page_view(_pack_g64_reference_rows(prior), 131072), slots, latent)
        if layer in INDEX_SOURCES:
            indices = _sample_indices(batch, q, length, ratio, generator)
        query = torch.randn(tokens, HEADS, DIM, dtype=torch.bfloat16, generator=generator).npu()
        sink = torch.randn(HEADS, generator=generator).npu()
        swa = torch.randn(batch * ring, PAGE, DIM, dtype=torch.bfloat16, generator=generator)
        layers[layer] = (
            owner,
            query,
            sink,
            _page_view(swa, 131072),
            dict(sources[ratio], cmp_sparse_indices=indices),
        )

    packed_sources, packed_long_table, packed_swa = pack_test_caches(
        caches, layers, device_table, swa_table, batch * ring
    )
    int8_spec = SimpleNamespace(cache_dtype_str=DSV41_INT8_CACHE_DTYPE)

    def forward(packed_layout):
        outputs = []
        for layer, (owner, query, sink, swa, kwargs) in layers.items():
            cache, slots, latent = (packed_sources if packed_layout else caches)[owner]
            if owner == layer:
                update = pack_long_kv_int8(latent)
                op.npu_scatter_nd_update_sk(cache.squeeze(2), slots, update)
            ratio = kwargs["cmp_ratio"]
            if packed_layout:
                swa, packed_swa_table = packed_swa[layer]
                # Exercise the serving call site with the slot-packed cache.
                impl = SimpleNamespace(
                    role=SimpleNamespace(compress_ratio=ratio, has_long_context=True),
                    topology=SimpleNamespace(index_topk=TOPK),
                    long_kv_source_prefix="long_kv",
                )
                attn = SimpleNamespace(
                    dsa_attn=SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=swa)),
                    attn_sink=sink,
                    softmax_scale=kwargs["softmax_scale"],
                )
                meta = SimpleNamespace(
                    swa=SimpleNamespace(
                        num_reqs=batch,
                        query_start_loc=kwargs["cu_seqlens_q"],
                        seq_lens=kwargs["seqused_ori_kv"],
                        block_table=packed_swa_table,
                        replay_block_table=None,
                        ori_sparse_indices=None,
                        ori_topk_length=None,
                        ori_mask_mode=4,
                        ori_win_left=WINDOW - 1,
                        ori_win_right=0,
                    ),
                    attention=SimpleNamespace(
                        block_table=packed_long_table,
                        cache_seq_lens=kwargs["seqused_cmp_kv"],
                        cmp_residual=kwargs["cmp_residual_kv"],
                        smla_metadata=kwargs["metadata"],
                    ),
                )
                source = SimpleNamespace(kv_cache=cache, spec=int8_spec)
                with override_forward_context(SimpleNamespace(no_compile_layers={"long_kv": source})):
                    result = AscendDSAV41Impl._forward_attention(
                        impl, attn, query, meta, kwargs["cmp_sparse_indices"].squeeze(1)
                    )
            else:
                result = op.npu_sparse_flash_mla_int8_kv(query, ori_kv=swa, cmp_kv=cache, sinks=sink, **kwargs)[0]
            outputs.append(result)
        return outputs

    def cpu_reference():
        """Evaluate the original cache after the per-layer run has written its new rows."""
        swa_meta = SimpleNamespace(
            query_start_loc=torch.arange(batch + 1) * q,
            seq_lens=torch.full((batch,), length),
            block_table=swa_table.cpu(),
            storage_block_size=PAGE,
        )
        for layer, (owner, query, sink, swa, kwargs) in layers.items():
            ratio = kwargs["cmp_ratio"]
            if owner == layer:
                decoded = _dequantize_g64_reference(caches[owner][0].cpu())
                long_meta = SimpleNamespace(
                    block_table=long_table,
                    cache_seq_lens=torch.full((batch,), length // ratio),
                    storage_block_size=PAGE // ratio,
                )
            yield small_op_attention(
                query.cpu(),
                positions,
                swa.cpu(),
                swa_meta,
                source_cache=decoded,
                source_metadata=long_meta,
                compress_ratio=ratio,
                window_size=WINDOW,
                compressed_indices=kwargs["cmp_sparse_indices"].cpu().squeeze(1),
                sinks=sink.cpu(),
                softmax_scale=kwargs["softmax_scale"],
            )

    return forward, cpu_reference


@pytest.fixture(scope="module")
def int8_kv_reference_runtime():
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("INT8 KV attention requires Ascend A2 or A3")
    assert enable_custom_op(), "Build and enable the vLLM Ascend custom operators"
    register_all_kvcache_specs(None)

    # The CPU reference issues many small per-query matrix multiplies.
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.usefixtures("int8_kv_reference_runtime")
@pytest.mark.parametrize(
    ("batch", "query_length", "context"),
    [(1, 1, 32768), (1, 64, 32768), (8, 1, 8192)],
)
def test_int8_kv_attention_matches_cpu_reference(batch, query_length, context):
    run, cpu_reference = _make_int8_kv_reference_chain(batch, query_length, context)
    separate = run(packed_layout=False)
    packed = run(packed_layout=True)
    for layer, (expected, separate_out, packed_out) in enumerate(
        zip(cpu_reference(), separate, packed, strict=True), 2
    ):
        separate_out, packed_out = separate_out.cpu(), packed_out.cpu()
        torch.testing.assert_close(packed_out, separate_out, rtol=0, atol=0)
        # The native online softmax rounds probabilities to BF16 before PV.
        torch.testing.assert_close(
            packed_out,
            expected,
            rtol=0.025,
            atol=0.004,
            msg=lambda msg, layer=layer: f"Layer {layer}, mode 1 vs CPU reference\n{msg}",
        )
