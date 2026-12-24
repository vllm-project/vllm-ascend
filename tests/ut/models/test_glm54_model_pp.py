# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the GLM-5.4 model, checkpoint loader and PP relay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from vllm import envs
from vllm.distributed import parallel_state
from vllm.model_executor import offloader
from vllm.model_executor.models import deepseek_v2
from vllm.model_executor.models.utils import PPMissingLayer, extract_layer_index
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.models.glm54 import model, pipeline
from vllm_ascend.models.glm54.config import LoopConfig


class _Decoder(nn.Module):
    """Keep real layer names, buffers and wrapper construction. Stub NPU compute."""

    def __init__(self, *, vllm_config, prefix, config, topk_indices_buffer, index_group_builder):
        super().__init__()
        self.layer_idx = slot = extract_layer_index(prefix)
        self.hidden_size = config.hidden_size
        self.use_mha = self.use_sequence_parallel_moe = False
        self.routed_scaling_factor = 1.0
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.mlp = nn.Linear(2, 2, bias=False)
        self.self_attn = nn.Module()
        self.self_attn.q_b_proj = nn.Linear(2, 2, bias=False)
        shared = config.index_topk_pattern[slot] == "S" and config.indexer_types[slot] == "shared"
        self.self_attn.indexer = None if shared else nn.Linear(2, 2, bias=False)
        wrapper = nn.Module()
        wrapper.hidden_size, wrapper.output_token_shard_size = 2, 1
        attn = AscendMLAAttention.__new__(AscendMLAAttention)
        nn.Module.__init__(attn)
        attn.layer_name = f"{prefix}.self_attn.attn"
        attn.impl = AscendSFAImpl.__new__(AscendSFAImpl)
        attn.impl.topk_indices_buffer = topk_indices_buffer
        attn.impl.use_index_cache = shared
        attn.kv_cache = (torch.zeros(2, 8, 1, 2),)
        attn.get_kv_cache_spec = lambda _: SimpleNamespace(num_kv_heads=1, head_size=2, dtype=torch.float32)
        wrapper.mla_attn = attn
        self.self_attn.mla_attn = wrapper
        vllm_config.compilation_config.static_forward_context[attn.layer_name] = attn
        vllm_config.compilation_config.static_all_moe_layers.append(f"{prefix}.mlp.experts")

    def forward(self, positions, hidden, residual, scaling):
        # The synthetic later pass depends on both relayed quantities.
        attn = self.self_attn.mla_attn.mla_attn
        count = len(hidden)
        stream = hidden if residual is None else hidden + residual
        if isinstance(self, model.Glm54LaterCycleLayer):
            source = attn._source_ref()
            value = source.kv_cache[0][1, :count, 0] + source.impl.topk_indices_buffer[:count, :1]
        else:
            value = torch.full_like(stream, self.layer_idx + 1)
            attn.kv_cache[0][1, :count, 0].copy_(stream)
            if self.self_attn.indexer is not None and attn.impl.use_index_cache:
                attn.impl.topk_indices_buffer[:count].fill_(self.layer_idx)
        return value, stream


class _Norm(nn.Module):
    def forward(self, hidden, residual=None):
        return hidden if residual is None else (hidden + residual, residual)


class TestGlm54PP(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace()
        self.enterContext(patch.object(parallel_state, "get_pp_group", return_value=self.group))
        self.enterContext(patch.object(offloader, "get_offloader", return_value=SimpleNamespace(wrap_modules=list)))
        self.enterContext(patch.object(deepseek_v2, "current_platform", SimpleNamespace(device_type="cpu")))
        self.enterContext(patch.object(deepseek_v2, "VocabParallelEmbedding", return_value=nn.Identity()))
        self.enterContext(patch.object(deepseek_v2, "RMSNorm", return_value=_Norm()))
        self.enterContext(patch.object(deepseek_v2, "get_fused_shared_expert_layers", return_value=[]))
        self.enterContext(patch.object(model, "validate_glm54_config", return_value=LoopConfig(2, 4, 128)))
        self.enterContext(patch.object(model, "DeepseekV2DecoderLayer", _Decoder))
        self.enterContext(patch.object(model.Glm54LaterCycleLayer, "forward", _Decoder.forward))

    def stage(self, parts, rank, pattern="FSFSFS", prefetch_group_size=0):
        self.group.rank_in_group = rank
        self.group.world_size = len(parts)
        text = SimpleNamespace(
            hidden_size=2,
            vocab_size=4,
            index_topk=2,
            rms_norm_eps=1e-5,
            n_routed_experts=1,
            num_hidden_layers=6,
            loop_prelude_layers=2,
            loop_layers=2,
            loop_cycles=2,
            indexer_types=["full" if char == "F" else "shared" for char in pattern],
        )
        config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=text, hf_text_config=text),
            offload_config=SimpleNamespace(
                offload_backend="auto", prefetch=SimpleNamespace(offload_group_size=prefetch_group_size)
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
            compilation_config=SimpleNamespace(static_forward_context={}, static_all_moe_layers=[]),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=len(parts),
                enable_eplb=False,
                eplb_config=SimpleNamespace(num_redundant_experts=0),
            ),
        )
        with patch.object(envs, "VLLM_PP_LAYER_PARTITION", ",".join(map(str, parts))):
            stage = model.Glm54Model(vllm_config=config, prefix="model")
        for cycle, gate in enumerate(stage.damp_gates):
            nn.init.constant_(gate.proj.weight, 0.1)
            nn.init.constant_(gate.proj.bias, cycle - 0.5)
        self.assertEqual(len(text.indexer_types), 6)
        self.assertEqual(isinstance(stage.embed_tokens, PPMissingLayer), rank != 0)
        self.assertEqual(isinstance(stage.norm, PPMissingLayer), rank != len(parts) - 1)
        return stage

    def execute(self, parts, pattern):
        inputs = torch.arange(6, dtype=torch.float32).view(3, 2)
        packet = None
        order = []
        for rank in range(len(parts)):
            stage = self.stage(parts, rank, pattern)
            for layer in stage.layers[stage.start_layer : stage.end_layer]:
                layer.register_forward_pre_hook(lambda layer, _: order.append(layer.layer_idx))
            if packet is not None:
                buffers = stage.make_empty_intermediate_tensors(3, torch.float32, "cpu")
                self.assertEqual(buffers.tensors.keys(), packet.tensors.keys())
                for key, tensor in packet.tensors.items():
                    buffers[key].copy_(tensor)
                packet = buffers
            meta = {
                layer.layer_name: SimpleNamespace(
                    num_actual_tokens=3,
                    slot_mapping=torch.arange(8, 11),
                    query_start_loc=torch.tensor([0, 3]),
                    seq_lens=torch.tensor([8]),
                )
                for layer in stage.relay.layers.values()
            }
            with patch.object(pipeline, "_step_metadata", return_value=meta):
                packet = stage(None, torch.arange(3).repeat(3, 1), intermediate_tensors=packet, inputs_embeds=inputs)
            if rank < len(parts) - 1:
                self.assertIsInstance(packet, IntermediateTensors)
                self.assertNotIn("residual", packet.tensors)
                self.assertEqual("pp_kv_2" in packet.tensors, stage.end_layer == 4)
        self.assertEqual(order, list(range(8)))
        return packet

    def test_partitions_match_single_stage(self):
        for pattern in ("FSFSFS", "FFFFFF", "FSFSSS"):
            baseline = self.execute((8,), pattern)
            for parts in ((4, 4), (2, 6), (6, 2), (2, 4, 2), (2, 2, 2, 2)):
                if pattern[4] == "S" and parts[-1] == 2:
                    continue  # A hidden-only coda cut needs its own anchor.
                with self.subTest(parts=parts, pattern=pattern):
                    torch.testing.assert_close(self.execute(parts, pattern), baseline)

    def test_prefetch_requires_separate_loop_stages(self):
        for parts in ((2, 6), (6, 2), (2, 4, 2)):
            with self.subTest(parts=parts), self.assertRaisesRegex(ValueError, "between loop cycles"):
                self.stage(parts, 0, prefetch_group_size=3)
        stage = self.stage((4, 4), 1, prefetch_group_size=3)
        self.assertEqual(stage.relay.incoming.kv_slots, (2, 3))

    def test_remote_ownership_and_moe_order(self):
        for rank, expected in enumerate(((0, 1), (2, 3), (2, 3), (6, 7))):
            stage = self.stage((2, 2, 2, 2), rank)
            calls = stage.compilation_config.static_all_moe_layers
            self.assertEqual([extract_layer_index(name) for name in calls], list(expected))
        stage = self.stage((4, 4), 1)
        self.assertIs(stage.layers[4].mlp, stage.layers[2].mlp)
        self.assertIsNone(stage.layers[2].self_attn.indexer)
        self.assertIsNone(stage.layers[7].self_attn.indexer)
        source = stage.layers[2].self_attn.mla_attn.mla_attn
        self.assertTrue(source.impl.has_kv_reuse_cache)
        self.assertIs(stage.layers[4].self_attn.mla_attn.mla_attn._source_ref(), source)
        self.assertIs(stage.relay.topk[2], stage.layers[5].self_attn.mla_attn.mla_attn.impl.topk_indices_buffer)
        self.assertNotIn("layers.4.mlp.weight", dict(stage.named_parameters()))

    def test_int8_cache_planner_sees_identical_replica_specs(self):
        def specs(stage):
            result = {}
            for slot, attn in stage.relay.layers.items():
                attn.num_heads, attn.kv_lora_rank, attn.qk_rope_head_dim = 8, 512, 64
                attn.impl.enable_sparse_sfa_c8 = True
                attn.impl.sfa_qsfa_packed_kv_head_dim = 656
                attn.impl.kv_cache_dtype, attn.impl.c8_cache_dtype = "int8", torch.int8
                # Upstream derives leadership from the actual indexer module.
                base = MLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=576,
                    dtype=torch.bfloat16,
                    cache_role=SparseCacheRole.SPARSE,
                    topk_buffer_width=2048,
                    is_index_group_leader=stage.layers[slot].self_attn.indexer is not None,
                )
                result[slot] = attn._get_ascend_cache_layout(stage.vllm_config, base, is_draft=False)
            return result

        source = specs(self.stage((4, 4), 0))
        replicas = specs(self.stage((4, 4), 1))
        self.assertEqual(source, replicas)
        self.assertEqual([slot for slot, spec in replicas.items() if spec.is_index_group_leader], [2])
        self.assertEqual(replicas[2].head_size, 656)

    def test_sequence_parallel_shards_finish_before_gate(self):
        stage = self.stage((2, 2, 2, 2), 1)
        observed = []

        class ShardedLayer(nn.Module):
            use_sequence_parallel_moe = True

            def forward(self, positions, hidden, residual, scaling, input_is_sequence_parallel=False):
                observed.append((len(hidden), input_is_sequence_parallel))
                return hidden[:2], torch.ones_like(hidden[:2])

        stage.layers[2] = ShardedLayer()
        stage.layers[3] = ShardedLayer()
        inputs = torch.arange(6, dtype=torch.float32).view(3, 2)
        packet = IntermediateTensors({"hidden_states": inputs})
        gathered = torch.cat((inputs + 1, torch.zeros(1, 2)))
        with (
            patch.object(model, "tensor_model_parallel_all_gather", return_value=gathered) as gather,
            patch.object(pipeline, "_step_metadata", return_value=None),
        ):
            result = stage(None, torch.arange(3), intermediate_tensors=packet)
        self.assertEqual(observed, [(3, False), (2, True)])
        gather.assert_called_once()
        torch.testing.assert_close(gather.call_args.args[0], inputs[:2] + 1)
        torch.testing.assert_close(result["hidden_states"], stage.damp_gates[0](inputs, inputs + 1))

    def test_checkpoint_loads_physical_replicas_and_shifted_coda(self):
        wrapper = model.Glm54ForCausalLM.__new__(model.Glm54ForCausalLM)
        nn.Module.__init__(wrapper)
        wrapper.model = self.stage((4, 4), 1)
        wrapper.quant_config = None
        weights = [
            (f"model.language_model.layers.{slot}.{suffix}.weight", torch.full((2, 2), float(slot)))
            for slot in range(7)
            for suffix in ("mlp", "self_attn.q_b_proj", "self_attn.indexer")
        ]
        for cycle in range(2):
            weights.append((f"loop_region_gate_1_{cycle}.weight", torch.ones(1, 2)))
            weights.append((f"loop_region_gate_1_{cycle}.bias", torch.ones(1)))
        with patch.object(deepseek_v2, "fused_moe_make_expert_params_mapping", return_value=[]):
            loaded = wrapper.load_weights(iter(weights))
        self.assertEqual(loaded, set(dict(wrapper.named_parameters())))
        self.assertNotIn("model.layers.2.self_attn.indexer.weight", loaded)
        self.assertIn("model.layers.6.self_attn.indexer.weight", loaded)
        torch.testing.assert_close(wrapper.model.layers[4].mlp.weight, torch.full((2, 2), 2.0))
        torch.testing.assert_close(wrapper.model.layers[6].self_attn.q_b_proj.weight, torch.full((2, 2), 4.0))
