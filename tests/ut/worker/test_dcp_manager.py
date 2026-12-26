# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.config import AttentionConfig, ParallelConfig

from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class TestDCPManager(TestCase):
    def test_speculators_partition_with_draft_topology(self):
        for cls in (AscendTargetDependentARSpeculator, AscendDSparkSpeculator):
            for size in (1, 2, 8):
                with (
                    self.subTest(cls=cls.__name__, size=size),
                    patch(f"{cls.__module__}.get_dcp_group", return_value=SimpleNamespace(rank_in_group=1)),
                ):
                    parallel = ParallelConfig(
                        tensor_parallel_size=size, decode_context_parallel_size=size, cp_kv_cache_interleave_size=4
                    )
                    config = SimpleNamespace(
                        parallel_config=parallel,
                        attention_config=AttentionConfig(),
                        model_config=SimpleNamespace(dtype=torch.bfloat16),
                    )
                    speculator = cls.__new__(cls)
                    speculator.dtype = config.model_config.dtype
                    speculator.vllm_config = speculator.draft_vllm_config = config
                    speculator.speculative_config = SimpleNamespace(
                        moe_backend=None, attention_backend=None, kv_cache_dtype=None
                    )
                    speculator.requires_non_causal = True
                    speculator._init_dcp()
                    self.assertEqual(speculator.use_dcp, size > 1)
                    if size == 1:
                        self.assertIsNone(speculator.dcp_manager)
                    else:
                        lengths = torch.tensor([4, 8, 9, 16])
                        local = speculator.dcp_manager.prepare_dcp_local_seq_lens_cpu(lengths)
                        self.assertEqual(local.tolist(), [0, 4, 4, 8 if size == 2 else 4])
