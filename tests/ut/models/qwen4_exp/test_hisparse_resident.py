# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Native MX page layout and request remapping."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.models.qwen4_exp.hisparse_offload import prepare_offload
from vllm_ascend.models.qwen4_exp.hisparse_resident import bind_resident_qsa, prepare_resident_qsa
from vllm_ascend.utils import vllm_version_is


def _i32(values):
    return torch.tensor(values, dtype=torch.int32)


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Requires Core's device residency table")
@pytest.mark.parametrize(
    "layers,gdn_bytes,cold,dtype,tp",
    [
        (10, 557056, False, "mxfp4", 4),
        (10, 1079296, True, "mxfp4", 2),
        (12, 417792, True, "mxfp4", 2),
        (6, 557056, True, "mxfp8", 2),
    ],
)
def test_native_pages_do_not_alias_without_draft(monkeypatch, layers, gdn_bytes, cold, dtype, tp):
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block
    from vllm.v1.hisparse.layout import HISPARSE_DEVICE_SUFFIX
    from vllm.v1.hisparse.runtime import PagedCacheView
    from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec, SparseCacheRole
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from tests.ut.core.test_kv_cache_config_builder import builder_inputs, make_hisparse_runtime
    from vllm_ascend.core.kv_cache_compat import register_all_kvcache_specs
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
    from vllm_ascend.models.qwen4_exp import hisparse_offload
    from vllm_ascend.models.qwen4_exp.c8_formats import qsa_c8_row_width, qsa_mx_format

    register_all_kvcache_specs(None)
    config = make_hisparse_runtime("qwen4_exp", KVCacheLayout.BLNHC)
    config.parallel_config = SimpleNamespace(
        tensor_parallel_size=tp,
        world_size=tp,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        distributed_executor_backend="ray",
    )
    config.cache_config.cache_dtype = dtype
    config.cache_config.enable_prefix_caching = False
    config.cache_config.prefix_cache_retention_interval = None
    limit = config.model_config.max_model_len = 16384
    options = {"host_pool_gib": 1, "qsa_resident_max_len": limit}
    if cold:
        options.update(qsa_cold_start=64, qsa_cold_pages=6)
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_consumer", kv_connector_extra_config=options
    )
    fmt = qsa_mx_format(dtype)
    width = qsa_c8_row_width(fmt, 1, 256)
    layer = SimpleNamespace(qsa_kv_format=fmt, head_dim=256, num_kv_heads=1, _resident_qsa_limit=limit)
    spec = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=width // 2,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    specs = {f"qsa{i}": spec for i in range(layers)}
    specs["indexer"] = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, cache_role=SparseCacheRole.INDEXER
    )
    specs["gdn"] = MambaSpec(block_size=128, shapes=((gdn_bytes,),), dtypes=(torch.uint8,))
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, builder_inputs(specs))
    budget = _pool_bytes_per_block(config, groups)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=2)
    assert plan.hisparse_host_block_stride == layers * 128 * width
    monkeypatch.setattr(hisparse_offload, "mapped_qsa_pages", lambda *_: None)
    table = torch.ones((1, limit // 128), dtype=torch.int32)
    count = 0
    for tensor in plan.kv_cache_tensors:
        if not tensor.layers[0].endswith(HISPARSE_DEVICE_SUFFIX):
            continue
        assert tensor.size == plan.num_blocks * budget
        slab = torch.zeros(tensor.size, dtype=torch.uint8)
        for i in range(len(tensor.layers)):
            view = PagedCacheView.bind(
                slab,
                dtype=torch.bfloat16,
                row_width=width // 2,
                block_size=128,
                byte_offset=tensor.offset + i * tensor.layer_stride,
                block_stride=tensor.block_stride,
                num_blocks=2,
            )
            if cold:
                cache = SimpleNamespace(
                    view=view, block_table=table, runtime=SimpleNamespace(host_pool=SimpleNamespace())
                )
                offload = hisparse_offload.bind_offload(layer, cache)
                native, lane, step = offload.native, offload.lane, hisparse_offload.LANES
            else:
                native, lane, step = bind_resident_qsa(layer, view.cache, table, limit), 0, fmt.resident_packing
            for bank in range(fmt.resident_packing):
                idx = step + lane + bank * (step // fmt.resident_packing)
                for plane in (native.key, native.value, native.key_scale, native.value_scale):
                    raw = plane[idx].view(torch.uint8)
                    assert not raw.any()
                    raw.fill_(1)
            count += 1
    assert count == layers


def test_c4_banks_follow_request_order():
    storage = torch.empty((8, 128, 272), dtype=torch.uint8)[::2]
    table = _i32([[2, 1, 0, 0], [3, 0, 0, 0]])
    layer = SimpleNamespace(qsa_kv_format=QSAKVCacheFormat.MXFP4_C4, head_dim=256, num_kv_heads=1)
    native = bind_resident_qsa(layer, storage, table, 512)
    meta = SimpleNamespace(
        num_reqs=2, num_actual_tokens=5, req_id_per_token=_i32([0, 1, 1, 1, 0]), slot_mapping=_i32([0, 0, 0, 0, -1])
    )
    idx = SimpleNamespace(logical_positions=_i32([127, 254, 255, 256, 0]), seq_lens=_i32([128, 257]))
    batch = prepare_resident_qsa(native, meta, idx, _i32([1, 0]), _i32([-1] * 5))
    assert batch.table.tolist() == [[6, 7, 0, 0], [4, 5, 2, 3]]
    assert batch.slots.tolist() == [6 * 128 + 127, 5 * 128 + 126, 5 * 128 + 127, 2 * 128, -1]


@pytest.mark.parametrize("rows,packing,decodes", [(3, 1, 1), (4, 2, 4)])
def test_mtp_and_prefill_cross_cold_boundaries(rows, packing, decodes):
    # Requests cross the scratch block boundary and the cold tail, then a
    # resident decode and an invalid row exercise the persistent read table.
    starts = _i32([8, 14, 15, 2]) * 128 - 1
    cache = SimpleNamespace(
        runtime=SimpleNamespace(request_state_indices=_i32([2, 0, 1, -1])),
        block_table=torch.arange(1, 7, dtype=torch.int32)[None, :] + 10 * torch.arange(4, dtype=torch.int32)[:, None],
    )
    table_name = "source_block_table" if vllm_version_is("0.35.0") else "host_block_table"
    setattr(cache, table_name, torch.arange(100, 164, dtype=torch.int32).view(4, 16))
    positions = (starts[:, None] + torch.arange(rows, dtype=torch.int32)).flatten()
    indexer = SimpleNamespace(seq_lens=starts + rows, logical_positions=positions)
    metadata = SimpleNamespace(
        max_query_len=rows,
        num_reqs=4,
        num_actual_tokens=4 * rows,
        num_decodes=decodes,
        num_decode_tokens=decodes * rows,
        req_id_per_token=torch.arange(4, dtype=torch.int32).repeat_interleave(rows),
        query_start_loc=torch.arange(5, dtype=torch.int32) * rows,
        slot_mapping=torch.ones_like(positions),
    )
    plan = prepare_offload(cache, metadata, indexer, 2, 14, 16 * 128, cache_groups=True, packing=packing)
    assert plan.write_host.tolist() == [[107, 108], [129, -1], [-1, -1], [-1, -1]]
    assert plan.partial[0].item() == 107
    first_cold = 21 + 2 // packing
    assert plan.write_device[0].tolist() == [first_cold * 6 + 5, (first_cold + 1) * 6]
    if decodes == 1:
        assert plan.restore[0, 2:14].tolist() == list(range(118, 130))
    else:
        assert plan.persistent.tolist() == [False, False, True, False]
    for lane, batch in enumerate(plan.batches):
        table = batch.table if decodes == 1 else plan.read_tables[lane]
        assert batch.slots[-rows:].eq(-1).all() and not table[-1].any()
        # Last verification token in a cold page and first token of the next one.
        assert batch.slots[:2].tolist() == [table[0, 7].item() * 128 + 127, table[0, 8].item() * 128]
