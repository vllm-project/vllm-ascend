# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Lean UTs for 310P MRv2 MTP (rejection offset, capture-safe draft step, RoPE flag).

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.ut.base import TestBase
from vllm_ascend._310p.ops.rotary_embedding import AscendRotaryEmbedding310
from vllm_ascend._310p.worker.v2.spec_decode.aclgraph import AutoRegressiveAclGraphManager310
from vllm_ascend._310p.worker.v2.spec_decode.mtp_speculator import AscendMTPSpeculator310
from vllm_ascend._310p.worker.v2.spec_utils import (
    greedy_rejection_sample_cpu,
    probabilistic_rejection_sample_cpu,
    set_draft_step_host,
    update_draft_inputs_cpu,
)
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class TestMRv2Mtp310(TestBase):
    def test_greedy_rejection_uses_logit_idx_plus_one(self):
        # draft_sampled[logit_idx+1] must match argmax(logits[logit_idx]) to accept.
        target_logits = torch.tensor(
            [
                [0.1, 0.9, 0.0],  # predicts token 1
                [0.0, 0.2, 0.8],  # bonus → token 2
            ],
            dtype=torch.float32,
        )
        draft_sampled = torch.tensor([7, 1], dtype=torch.int32)
        cu_num_logits = torch.tensor([0, 2], dtype=torch.int32)

        sampled, num_sampled, _, _ = greedy_rejection_sample_cpu(
            target_logits, draft_sampled, cu_num_logits, num_speculative_steps=1
        )

        self.assertEqual(num_sampled.tolist(), [2])
        self.assertEqual(sampled[0, :2].tolist(), [1, 2])

    @patch.object(torch.Tensor, "record_stream", lambda self, stream: None)
    def test_probabilistic_rejection_accepts_when_u_below_p_draft(self):
        """Accept a one-hot draft iff u < p(draft)."""
        # After softmax, token1 dominates first row → p(draft=1) high.
        target_logits = torch.tensor(
            [
                [-torch.inf, 5.0, -torch.inf],
                [-torch.inf, -torch.inf, 5.0],
            ],
            dtype=torch.float32,
        )
        draft_sampled = torch.tensor([9, 1], dtype=torch.int32)  # draft at +1 is 1
        cu_num_logits = torch.tensor([0, 2], dtype=torch.int32)
        temperature_np = np.array([0.8], dtype=np.float32)
        idx_mapping_np = np.array([0], dtype=np.int32)

        with patch(
            "vllm_ascend._310p.worker.v2.spec_utils._draw_uniform",
            return_value=0.0,
        ):
            sampled, num_sampled, _, _ = probabilistic_rejection_sample_cpu(
                target_logits,
                draft_sampled,
                cu_num_logits,
                num_speculative_steps=1,
                temperature_np=temperature_np,
                idx_mapping_np=idx_mapping_np,
                source_generators={},
            )

        self.assertEqual(int(num_sampled[0].item()), 2)
        self.assertEqual(int(sampled[0, 0].item()), 1)  # accepted draft
        self.assertEqual(int(sampled[0, 1].item()), 2)  # bonus from last logit row

    @patch.object(torch.Tensor, "record_stream", lambda self, stream: None)
    def test_probabilistic_rejection_recovers_when_u_rejects_draft(self):
        """u >= p(draft) → recovered token from residual (draft mass zeroed)."""
        target_logits = torch.tensor(
            [
                [0.0, 5.0, 4.0],  # draft=1; residual keeps token 2
                [1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        draft_sampled = torch.tensor([0, 1], dtype=torch.int32)
        cu_num_logits = torch.tensor([0, 2], dtype=torch.int32)
        temperature_np = np.array([1.0], dtype=np.float32)
        idx_mapping_np = np.array([0], dtype=np.int32)

        with patch(
            "vllm_ascend._310p.worker.v2.spec_utils._draw_uniform",
            return_value=0.999,  # Reject the draft.
        ):
            sampled, num_sampled, _, _ = probabilistic_rejection_sample_cpu(
                target_logits,
                draft_sampled,
                cu_num_logits,
                num_speculative_steps=1,
                temperature_np=temperature_np,
                idx_mapping_np=idx_mapping_np,
                source_generators={},
            )

        self.assertEqual(int(num_sampled[0].item()), 1)
        # Recovered must not be the rejected draft token 1.
        self.assertNotEqual(int(sampled[0, 0].item()), 1)

    def test_prepare_decode_inputs_advances_sample_src_positions(self):
        """Upstream K>1 path passes sample_src_positions; CPU fallback must accept it."""
        from vllm_ascend._310p.worker.v2.spec_utils import prepare_decode_inputs_cpu

        num_reqs = 2
        draft_tokens = torch.tensor([7, 8], dtype=torch.int32)
        target_seq_lens = torch.tensor([10, 12], dtype=torch.int32)
        num_rejected = torch.tensor([0, 1], dtype=torch.int32)
        sample_src_positions = torch.tensor([5, 6], dtype=torch.int64)
        input_buffers = SimpleNamespace(
            input_ids=torch.zeros(num_reqs, dtype=torch.int32),
            positions=torch.tensor([4, 5], dtype=torch.int64),
            query_start_loc=torch.zeros(num_reqs + 1, dtype=torch.int32),
            seq_lens=torch.zeros(num_reqs, dtype=torch.int32),
        )

        prepare_decode_inputs_cpu(
            draft_tokens,
            target_seq_lens,
            num_rejected,
            input_buffers,
            sample_src_positions,
            max_model_len=128,
            max_num_reqs=num_reqs,
            advance_draft_positions=True,
        )

        self.assertEqual(input_buffers.input_ids.tolist(), [7, 8])
        self.assertEqual(sample_src_positions.tolist(), [6, 7])
        self.assertEqual(input_buffers.positions.tolist(), [5, 6])
        self.assertEqual(input_buffers.seq_lens.tolist(), [11, 12])

    def test_update_draft_inputs_uses_host_step_under_capture(self):
        num_reqs = 2
        draft_tokens = torch.tensor([11, 22], dtype=torch.int32)
        current_draft_step = torch.tensor([99], dtype=torch.int64)  # must not .item() under capture
        hidden_states = torch.randn(num_reqs, 4)
        output_draft_tokens = torch.full((num_reqs, 2), -1, dtype=torch.int32)
        next_input_hidden_states = torch.zeros(num_reqs, 4)
        sample_src_positions = torch.tensor([9, 10], dtype=torch.int64)
        input_buffers = SimpleNamespace(
            input_ids=torch.zeros(num_reqs, dtype=torch.int32),
            positions=torch.tensor([3, 5], dtype=torch.int64),
            seq_lens=torch.tensor([4, 6], dtype=torch.int32),
        )
        set_draft_step_host(0)

        with patch("torch.npu.is_current_stream_capturing", return_value=True):
            update_draft_inputs_cpu(
                draft_tokens=draft_tokens,
                current_draft_step=current_draft_step,
                hidden_states=hidden_states,
                output_draft_tokens=output_draft_tokens,
                next_input_hidden_states=next_input_hidden_states,
                input_buffers=input_buffers,
                sample_src_positions=sample_src_positions,
                num_reqs=num_reqs,
                max_model_len=128,
                num_speculative_steps=2,
                advance_draft_positions=True,
            )

        self.assertEqual(output_draft_tokens[:, 0].tolist(), [11, 22])
        self.assertEqual(input_buffers.positions.tolist(), [4, 6])
        self.assertEqual(sample_src_positions.tolist(), [10, 11])

    def test_run_model_sets_rope_flag(self):
        flag_states: list[bool] = []

        def mock_parent_run(self, *args, **kwargs):
            del self, args, kwargs
            flag_states.append(AscendRotaryEmbedding310._is_drafting_update_enabled)
            return torch.zeros(1), torch.zeros(1)

        speculator = object.__new__(AscendMTPSpeculator310)
        with patch(
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.AscendTargetDependentARSpeculator._run_model",
            mock_parent_run,
        ):
            AscendMTPSpeculator310._run_model(
                speculator,
                num_tokens=1,
                attn_metadata=None,
                slot_mappings=None,
                num_tokens_across_dp=None,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )

        self.assertEqual(flag_states, [True])
        self.assertFalse(AscendRotaryEmbedding310._is_drafting_update_enabled)

    def test_decode_capture_routes_to_per_step(self):
        manager = object.__new__(AutoRegressiveAclGraphManager310)
        manager.is_draft_model_prefill = False
        called = {"per_step": False}

        def fake_per_step(*args, **kwargs):
            del args, kwargs
            called["per_step"] = True

        with patch.object(AutoRegressiveAclGraphManager310, "_capture_decode_per_step", fake_per_step):
            AutoRegressiveAclGraphManager310.capture(
                manager,
                forward_fn=lambda: None,
                model_state=object(),
                input_buffers=object(),
                block_tables=object(),
                attn_groups=[],
                kv_cache_config=object(),
            )

        self.assertTrue(called["per_step"])

    def test_prepare_decode_inputs_zeros_padded_input_ids(self):
        """Padded K=2 replay must zero stale step-0 token IDs in padded rows."""
        num_reqs = 3
        num_tokens_padded = 4
        speculator = object.__new__(AscendMTPSpeculator310)
        speculator.draft_tokens = torch.tensor(
            [[11, -1], [22, -1], [33, -1], [44, -1]],
            dtype=torch.int32,
        )
        speculator.input_buffers = SimpleNamespace(
            input_ids=torch.tensor([901, 902, 903, 904], dtype=torch.int32),
            positions=torch.tensor([4, 5, 6, 0], dtype=torch.int64),
            query_start_loc=torch.zeros(num_tokens_padded + 1, dtype=torch.int32),
            seq_lens=torch.zeros(num_tokens_padded, dtype=torch.int32),
        )
        speculator.sample_src_positions = torch.tensor([5, 6, 7, 0], dtype=torch.int64)
        speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
        speculator.max_num_reqs = num_tokens_padded

        input_batch = SimpleNamespace(seq_lens=torch.tensor([10, 12, 14, 0], dtype=torch.int32))
        num_rejected = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=num_tokens_padded,
            num_reqs=num_tokens_padded,
        )

        AscendMTPSpeculator310._prepare_decode_inputs(
            speculator,
            input_batch=input_batch,
            num_rejected=num_rejected,
            num_reqs=num_reqs,
            skip_attn=False,
            batch_desc=batch_desc,
        )

        self.assertEqual(speculator.input_buffers.input_ids.tolist(), [11, 22, 33, 0])
        self.assertEqual(speculator.sample_src_positions[:num_reqs].tolist(), [6, 7, 8])
        self.assertEqual(speculator.input_buffers.positions[:num_reqs].tolist(), [5, 6, 7])
        self.assertEqual(speculator.input_buffers.seq_lens.tolist(), [11, 12, 15, 0])

    def test_multi_step_decode_k3_full_graph_advances_draft_inputs(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                self._check_k3_full_graph_replay(packed)

    def _check_k3_full_graph_replay(self, packed: bool):
        """The second replay gets the previous outputs and clean pad IDs."""
        num_reqs = 2
        num_padded = 4
        speculator = object.__new__(AscendMTPSpeculator310)
        speculator.device = torch.device("cpu")
        speculator.max_num_reqs = num_padded
        speculator.current_draft_step = torch.zeros(1, dtype=torch.int32)
        speculator.idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
        speculator.draft_tokens = torch.full((num_reqs, 3), -1, dtype=torch.int32)
        speculator.draft_tokens[:, 0] = torch.tensor([10, 20], dtype=torch.int32)
        speculator.hidden_states = torch.zeros((num_reqs, 2))
        speculator.sample_src_positions = torch.tensor([4, 5])
        speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
        speculator.input_buffers = SimpleNamespace(
            input_ids=torch.tensor([10, 20, 0, 0], dtype=torch.int32),
            positions=torch.tensor([4, 5], dtype=torch.int64),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            seq_lens=torch.tensor([10, 12], dtype=torch.int32),
        )
        speculator.decode_cudagraph_manager = SimpleNamespace(run_fullgraph=MagicMock())
        speculator._compute_draft_slot_mappings = MagicMock(return_value={})
        if packed:
            speculator._last_decode_idx_mapping_np = np.array([1, 0], dtype=np.int64)
            speculator._last_decode_target_seq_np = np.array([10, 12], dtype=np.int64)
            speculator._last_num_rejected_cpu = torch.tensor([1, 0], dtype=torch.int32)
            speculator.block_tables = SimpleNamespace(
                num_kv_cache_groups=2,
                kernel_block_sizes=[16, 16],
                block_tables_cpu=[np.array([[3], [5]]), np.array([[7], [9]])],
                _slot_mapping_enabled=[True, False],
                slot_mappings=torch.zeros((2, num_padded), dtype=torch.int64),
            )
        seen_cg_modes: list[CUDAGraphMode] = []

        def fake_build_meta(**kwargs):
            seen_cg_modes.append(kwargs["cg_mode"])
            if packed:
                return {"layer": SimpleNamespace(seq_lens=torch.zeros(num_padded, dtype=torch.int32))}
            return None

        speculator._build_draft_attn_metadata = fake_build_meta
        first_hidden_states = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

        def replay(_desc):
            step = int(speculator.current_draft_step.item())
            if packed:
                meta = speculator._pending_draft_attn_metadata["layer"]
                self.assertEqual(meta.seq_lens.tolist(), [9 + step, 12 + step, 0, 0])
                self.assertEqual(
                    speculator.block_tables.slot_mappings.tolist(),
                    [[88 + step, 59 + step, -1, -1], [-1, -1, -1, -1]],
                )
            if step == 1:
                # Model the padded IDs that could otherwise survive from an earlier step.
                speculator.input_buffers.input_ids[num_reqs:].fill_(999)
                return torch.tensor([101, 102], dtype=torch.int64), first_hidden_states
            self.assertEqual(step, 2)
            self.assertEqual(speculator.input_buffers.input_ids.tolist(), [101, 102, 0, 0])
            torch.testing.assert_close(speculator.hidden_states, first_hidden_states)
            return torch.tensor([201, 202], dtype=torch.int32), torch.ones_like(first_hidden_states)

        speculator.decode_cudagraph_manager.run_fullgraph.side_effect = replay
        speculator._generate_draft = MagicMock()
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=num_padded,
            num_reqs=num_padded,
        )

        with patch(
            "vllm_ascend._310p.worker.v2.spec_utils.copy_prefix_310p",
            side_effect=lambda dest, values, offsets: dest.index_copy_(0, offsets[: values.numel()], values),
        ):
            AscendMTPSpeculator310._multi_step_decode(
                speculator,
                num_reqs=num_reqs,
                skip_attn=False,
                batch_desc=batch_desc,
                num_tokens_across_dp=None,
                seq_lens_cpu_upper_bound=torch.tensor([10, 12, 0, 0], dtype=torch.int32),
                num_speculative_steps=3,
            )

        self.assertEqual(speculator.decode_cudagraph_manager.run_fullgraph.call_count, 2)
        speculator._generate_draft.assert_not_called()
        self.assertEqual(seen_cg_modes, [CUDAGraphMode.FULL] * (1 if packed else 2))
        if packed:
            speculator._compute_draft_slot_mappings.assert_not_called()
        self.assertEqual(speculator.draft_tokens[:, 1].tolist(), [101, 102])
        self.assertEqual(speculator.draft_tokens[:, 2].tolist(), [201, 202])

    def test_propose_does_not_reuse_dummy_rejection_counts(self):
        speculator = object.__new__(AscendMTPSpeculator310)
        speculator._last_num_rejected_cpu = torch.tensor([3], dtype=torch.int32)
        counts_seen = []

        def propose(**kwargs):
            counts_seen.append(speculator._last_num_rejected_cpu.tolist())

        kwargs = dict(
            input_batch=SimpleNamespace(num_reqs=1),
            attn_metadata={},
            slot_mappings={},
            last_hidden_states=None,
            aux_hidden_states=None,
            num_sampled=None,
            last_sampled=None,
            next_prefill_tokens=None,
            temperature=None,
            seeds=None,
        )
        with patch.object(AscendTargetDependentARSpeculator, "propose", side_effect=propose):
            speculator.propose(**kwargs, num_rejected=torch.zeros(1, dtype=torch.int32), dummy_run=True)
            speculator.propose(**kwargs, num_rejected=torch.tensor([2], dtype=torch.int32))
        self.assertEqual(counts_seen, [[0], [2]])
        self.assertIsNone(speculator._last_num_rejected_cpu)

    def test_multi_step_decode_k2_with_full_graph_uses_fullgraph(self):
        """K=2 with FULL decode graph still replays the captured single-step graph."""
        num_reqs = 2
        speculator = object.__new__(AscendMTPSpeculator310)
        speculator.device = torch.device("cpu")
        speculator.current_draft_step = torch.zeros(1, dtype=torch.int32)
        speculator.idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
        speculator.draft_tokens = torch.full((num_reqs, 2), -1, dtype=torch.int32)
        speculator.hidden_states = torch.zeros((num_reqs, 2))
        speculator.sample_src_positions = torch.tensor([4, 5])
        speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
        speculator.input_buffers = SimpleNamespace(
            positions=torch.tensor([4, 5], dtype=torch.int64),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        )
        replay_tokens = torch.tensor([101, 102], dtype=torch.int32)
        speculator.decode_cudagraph_manager = SimpleNamespace(
            run_fullgraph=MagicMock(return_value=(replay_tokens, torch.ones_like(speculator.hidden_states)))
        )
        speculator._compute_draft_slot_mappings = MagicMock(return_value={})
        seen_cg_modes: list[CUDAGraphMode] = []

        def fake_build_meta(**kwargs):
            seen_cg_modes.append(kwargs["cg_mode"])
            return None

        speculator._build_draft_attn_metadata = fake_build_meta
        speculator._generate_draft = MagicMock()
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=num_reqs,
            num_reqs=num_reqs,
        )

        AscendMTPSpeculator310._multi_step_decode(
            speculator,
            num_reqs=num_reqs,
            skip_attn=False,
            batch_desc=batch_desc,
            num_tokens_across_dp=None,
            seq_lens_cpu_upper_bound=torch.tensor([10, 12], dtype=torch.int32),
            num_speculative_steps=2,
        )

        speculator.decode_cudagraph_manager.run_fullgraph.assert_called_once_with(batch_desc)
        speculator._generate_draft.assert_not_called()
        self.assertEqual(seen_cg_modes, [CUDAGraphMode.FULL])
        self.assertEqual(speculator.draft_tokens[:, 1].tolist(), [101, 102])
