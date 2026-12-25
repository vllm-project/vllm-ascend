# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.models.glm54.pd import mooncake_child, validate_pd


def config(producer, method="dflash"):
    role = "kv_producer" if producer else "kv_consumer"
    moon = dict(
        kv_connector="MooncakeConnectorV2",
        kv_role=role,
        kv_connector_extra_config=dict(use_layerwise=True, transfer_backend="memfabric"),
    )
    children = (
        [moon, dict(kv_connector="AscendStoreConnector", kv_role=role)]
        if producer
        else [dict(kv_connector="HiSparseConnector", kv_role=role), moon]
    )
    return NS(
        model_config=NS(hf_text_config=NS(model_type="glm_loop_text")),
        parallel_config=NS(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=16 if producer else 1,
        ),
        cache_config=NS(cache_dtype="int8"),
        attention_config=NS(hisparse_config=None if producer else {}),
        speculative_config=NS(method=method, prefill_context_kv_only=producer),
        kv_transfer_config=NS(
            kv_connector="MultiConnector", kv_role=role, kv_connector_extra_config={"connectors": children}
        ),
    )


@pytest.mark.parametrize("method", ["dflash", "dspark"])
@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize("pcp,tp,dp,dtype", [(8, 1, 16, "fp8"), (16, 1, 32, "int8"), (8, 4, 8, "int8")])
def test_pd_roles(method, producer, pcp, tp, dp, dtype):
    cfg = config(producer, method)
    cfg.cache_config.cache_dtype = dtype
    cfg.parallel_config.tensor_parallel_size = 1 if producer else tp
    cfg.parallel_config.prefill_context_parallel_size = pcp if producer else 1
    cfg.parallel_config.data_parallel_size = (32 if dtype == "int8" else 16) // pcp if producer else dp
    cfg.parallel_config.enable_expert_parallel = True
    assert mooncake_child(cfg) == int(not producer)
    validate_pd(cfg)
    cfg.speculative_config.prefill_context_kv_only = not producer
    with pytest.raises(ValueError, match="context_kv_only"):
        validate_pd(cfg)


@pytest.mark.parametrize("field", ["role", "order", "layerwise", "draft", "missing"])
def test_reject_unsafe_handoffs(field):
    cfg = config(False)
    children = cfg.kv_transfer_config.kv_connector_extra_config["connectors"]
    if field == "role":
        children[1]["kv_role"] = "kv_producer"
    elif field == "order":
        children.reverse()
    elif field == "layerwise":
        children[1]["kv_connector_extra_config"]["use_layerwise"] = False
    elif field == "draft":
        cfg.speculative_config.kv_cache_dtype = "int8"
    else:
        children.pop()
    with pytest.raises(ValueError, match="GLM-5.4"):
        validate_pd(cfg)


def test_saved_selection_is_owned_and_consumed_once():
    from vllm_ascend.models.glm54.loop import LoopKVCache

    window = NS(saved_physical_indices=None)
    physical = torch.tensor([[4, 2], [6, -1]], dtype=torch.int32)
    LoopKVCache.save_physical_topk(window, physical, True)
    physical.fill_(-1)
    q = torch.ones(2, 1, 4)
    meta = NS(num_decode_tokens=2, num_prefills=0)

    def attention(query, rope, cache, indices, *, indices_are_mapped, return_lse):
        assert indices_are_mapped and return_lse
        assert indices.tolist() == [[4, 2], [6, -1]]
        assert cache == "hot"
        return query, torch.zeros(1, 2, 1), torch.ones(1, 2, 1)

    impl = NS(index_group=NS(physical_kv_cache=lambda i: "hot"), index_group_index=0, _c8_physical_attention=attention)
    args = (window, impl, q, q, physical, meta, None)
    output, lse = LoopKVCache._hisparse_main(*args)
    torch.testing.assert_close(output, q)
    assert lse.eq(0).all()
    with pytest.raises(RuntimeError, match="selection"):
        LoopKVCache._hisparse_main(*args)


def test_window_stride_preserves_padding():
    from vllm_ascend.models.glm54.loop import _scale_window_slots

    assert _scale_window_slots(torch.tensor([-1, 0, 127, 128, 255]), 128, 3).tolist() == [-1, 0, 127, 384, 511]
