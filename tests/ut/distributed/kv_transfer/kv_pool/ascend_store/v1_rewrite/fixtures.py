# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec


def make_cache(*, hybrid=False, private=False):
    attention = AttentionSpec(block_size=8, num_kv_heads=1, head_size=16, dtype=torch.float16)
    groups = [KVCacheGroup.from_layers({"model.layers.0.attn": FullAttentionManager.layer_config(attention)})]
    if private:
        window = SlidingWindowManager.layer_config(attention, sliding_window=8, rebuilt_by_replay=True)
        groups.append(KVCacheGroup.from_layers({"model.layers.1.window": window}))
    if hybrid:
        state = MambaSpec(block_size=8, shapes=((8,),), dtypes=(torch.float16,))
        groups.append(
            KVCacheGroup.from_layers(
                {"model.layers.2.state": MambaManager.layer_config(state, enable_prefix_caching=True)}
            )
        )
    size = 4 if hybrid else 8
    return KVCacheConfig(16, [], groups, hash_block_size=size, cache_hit_alignment_tokens=size)


def engine_config(role="kv_both", tp=1, **extra):
    parallel = SimpleNamespace(
        world_size=tp,
        tensor_parallel_size=tp,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        cp_kv_cache_interleave_size=1,
        distributed_executor_backend=None,
    )
    model = Mock(
        model="unit-model",
        revision=None,
        dtype="float16",
        quantization=None,
        use_mla=False,
        hf_text_config=SimpleNamespace(),
    )
    model.get_total_num_kv_heads.return_value = 4
    model.hf_config.to_json_string.return_value = "{}"
    return SimpleNamespace(
        parallel_config=parallel,
        model_config=model,
        speculative_config=None,
        additional_config={},
        num_hash_lookahead_tokens=0,
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(block_size=8, cache_dtype="auto", prefix_match_unit=None),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=SimpleNamespace(kv_role=role, kv_connector_extra_config=extra),
    )
