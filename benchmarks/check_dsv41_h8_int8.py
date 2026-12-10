# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify H8 G64 attention with both cache layouts against a CPU reference."""

import math
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from tests.deepseek_v41_utils import pack_test_caches, small_op_attention
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
from vllm_ascend.core.kv_cache_compat import register_all_kvcache_specs
from vllm_ascend.core.kv_cache_interface import register_ascend_kv_cache_specs
from vllm_ascend.models.deepseek_v41.long_kv import pack_long_kv_int8
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

PAGE, HEADS, DIM, WINDOW, TOPK = 128, 8, 512, 128, 512
GROUP_SIZE = 64
SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
CASES = ((1, 1, 32768), (1, 64, 32768), (8, 1, 8192))


def page_view(data, stride_bytes):
    n, rows, width = data.shape
    stride = stride_bytes // data.element_size()
    backing = torch.empty(n, stride, dtype=data.dtype)
    backing[:, : rows * width].copy_(data.reshape(n, -1))
    return backing.npu().as_strided((n, rows, 1, width), (stride, width, width, 1))


def idx(x):
    return x.to(torch.int32).npu()


def sample_indices(batch, q, length, ratio):
    selected = []
    for _ in range(batch):
        for j in range(q):
            visible = (length - q + j + 1) // ratio
            # Always include the most recent visible row. Other rows are distinct.
            prev = torch.randperm(visible - 1, dtype=torch.int32)[: TOPK - 1].sort().values
            selected.append(torch.cat((prev, torch.tensor([visible - 1], dtype=torch.int32))))
    return torch.stack(selected).unsqueeze(1).npu()


def packed_rows(data):
    chunks = data.float().reshape(-1, DIM // GROUP_SIZE, GROUP_SIZE)
    scales = chunks.abs().amax(-1) / 127
    codes = (chunks / torch.where(scales == 0, 1, scales).unsqueeze(-1)).round().to(torch.int8)
    return torch.cat((codes.flatten(1), scales.view(torch.int8)), dim=-1).view(*data.shape[:-1], 544)


def dequantize_g64_reference(packed):
    """Decode signed codes and one FP32 scale per group into BF16 KV on CPU."""
    codes = packed[..., :DIM].unflatten(-1, (DIM // GROUP_SIZE, GROUP_SIZE))
    scales = packed[..., DIM:].contiguous().view(torch.float32)
    return (codes.float() * scales.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def make_chain(batch, q, length):
    torch.manual_seed(93)
    op = torch.ops._C_ascend
    tokens = batch * q
    npages = math.ceil(length / PAGE)
    # Only the final window plus the current chunk needs live SWA storage.
    ring = math.ceil((WINDOW + q - 1) / PAGE) + 1
    swa_table = idx(torch.arange(npages)[None, :] % ring + torch.arange(batch)[:, None] * ring)
    long_table = torch.randperm(batch * npages, dtype=torch.int32).view(batch, npages)
    device_table = idx(long_table)
    positions = torch.arange(length - q, length).repeat(batch)
    request = torch.arange(tokens)[:, None] // q
    sources, layers = {}, {}
    for ratio in (1, 2):
        cmp_len = length // ratio
        kwargs = dict(
            cu_seqlens_q=idx(torch.arange(batch + 1) * q),
            seqused_ori_kv=idx(torch.full((batch,), length)),
            seqused_cmp_kv=idx(torch.full((batch,), cmp_len)),
            cmp_residual_kv=idx(torch.full((batch,), length % 2)) if ratio == 2 else None,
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
            prior = torch.randn(batch * npages, physical_rows, DIM, dtype=torch.bfloat16)
            rows = positions // ratio
            coords = torch.stack((long_table[request[:, 0], rows // physical_rows], rows % physical_rows), dim=1)
            if ratio == 2:
                coords[positions % 2 == 0] = -1
            slots = idx(coords)
            latent = torch.randn(tokens, DIM, dtype=torch.bfloat16).npu()
            caches[owner] = (page_view(packed_rows(prior), 131072), slots, latent)
        if layer in INDEX_SOURCES:
            indices = sample_indices(batch, q, length, ratio)
        query = torch.randn(tokens, HEADS, DIM, dtype=torch.bfloat16).npu()
        sink = torch.randn(HEADS).npu()
        swa = torch.randn(batch * ring, PAGE, DIM, dtype=torch.bfloat16)
        layers[layer] = (owner, query, sink, page_view(swa, 131072), dict(sources[ratio], cmp_sparse_indices=indices))

    packed_sources, packed_long_table, packed_swa = pack_test_caches(
        caches, layers, device_table, swa_table, batch * ring
    )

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
                result = AscendDSAV41Impl._forward_attention(
                    impl, attn, query, meta, kwargs["cmp_sparse_indices"].squeeze(1), source_cache=cache
                )
            else:
                result = op.npu_sparse_flash_mla_g64(query, ori_kv=swa, cmp_kv=cache, sinks=sink, **kwargs)[0]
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
                decoded = dequantize_g64_reference(caches[owner][0].cpu())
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


if __name__ == "__main__":
    torch.set_num_threads(4)
    bootstrap_custom_op_env()
    torch.npu.set_device(0)
    if not enable_custom_op():
        raise RuntimeError("Build and enable the vLLM Ascend custom operators before running this check.")
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    for batch, query_length, context in CASES:
        run, cpu_reference = make_chain(batch, query_length, context)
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
        print(f"B={batch}, Q={query_length}, context={context}: 38 layers verified against CPU")
