# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.models.qwen4_exp.qsa import AscendQwen4ExpQSAQKVIndexerLinear
from vllm_ascend.ops import linear
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod


@pytest.mark.parametrize(("tp", "rank"), [(1, 0), (2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_mxfp_loader_packs_weight_and_scale_with_identical_tp_mapping(tp, rank):
    # Exercise the production merged loader, including TP>KV-head replication.
    # Only device/communication selection and config discovery are mocked.
    scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 32
    scheme.dynamic_mx_quant_scale_alg = 0
    config = SimpleNamespace(get_quant_method=lambda *args, **kwargs: AscendLinearMethod(scheme))
    replicas = max(tp // 2, 1)
    main = SimpleNamespace(
        num_kv_head_replicas=replicas,
        input_size=64,
        output_sizes=[256, 64 * replicas, 64 * replicas],
        tp_size=tp,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix="model.layers.3.self_attn.qkv_proj",
    )
    with patch.object(linear, "get_parallel_op", return_value=(None, rank, tp)):
        packed = AscendQwen4ExpQSAQKVIndexerLinear(main, 128)

    for reload_index in range(2):
        expected_weights, expected_scales = [], []
        for shard, size in enumerate([256, 64, 64, 128]):
            weight = ((torch.arange(size * 64).reshape(size, 64) + shard * 7 + reload_index) % 29 - 14).to(
                torch.float8_e4m3fn
            )
            scale = ((torch.arange(size * 2).reshape(size, 2) + shard * 11 + reload_index) % 251).to(torch.uint8)
            packed.weight.weight_loader(packed.weight, weight, shard)
            packed.weight_scale.weight_loader(packed.weight_scale, scale, shard)
            source_rank = 0 if shard == 3 else rank // replicas if shard in (1, 2) else rank
            width = size if shard == 3 else size * replicas // tp if shard in (1, 2) else size // tp
            expected_weights.append(weight[source_rank * width : (source_rank + 1) * width])
            expected_scales.append(scale[source_rank * width : (source_rank + 1) * width])

        # FP8 checkpoint bits and UINT8 scale bits must be preserved exactly.
        assert torch.equal(packed.weight.view(torch.uint8), torch.cat(expected_weights).view(torch.uint8))
        assert torch.equal(packed.weight_scale, torch.cat(expected_scales))
        assert packed.tp_rank == rank
