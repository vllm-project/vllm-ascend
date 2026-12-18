# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Qwen4Exp encoder's per-image query partition."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.model_executor.models import vision

from vllm_ascend.ascend_config import (
    AscendConfig,
    _validate_vision_sp,
    get_vision_sp_min_tokens,
    get_vision_sp_settings,
)
from vllm_ascend.models.qwen4_exp.vision_sp import _QueryParallelAttention, run_vision_sp


class TestVisionSP(TestCase):
    def setUp(self):
        self.group = SimpleNamespace(world_size=2, rank_in_group=0, ranks=[4, 5], device_group=object())
        self.grids = [[1, 2, 4], [1, 2, 6]]
        self.pixels = torch.arange(20).reshape(20, 1)
        self.visual = Mock(spatial_merge_unit=4, out_hidden_size=4, dtype=self.pixels.dtype)

    def test_gather_restores_images_before_projection(self):
        for world_size in (2, 4):
            with self.subTest(world_size=world_size):
                self._check_gather(world_size)

    def _check_gather(self, world_size):
        self.group.world_size = world_size
        self.group.ranks = list(range(4, 4 + world_size))
        attention = Mock(side_effect=lambda query, **kwargs: query)
        layer = _QueryParallelAttention(attention)
        full = self.pixels.view(1, 20, 1, 1)
        self.visual.side_effect = lambda *args, **kwargs: layer(
            query=full, key=full, value=full, cu_seqlens=torch.tensor([0, 8, 20])
        ).view(5, 4)
        by_rank = torch.cat([x.view(world_size, -1) for x in self.pixels.split([8, 12])], dim=1)

        def gather(output, local, group):
            self.assertIs(group, self.group.device_group)
            torch.testing.assert_close(local.flatten(), by_rank[self.group.rank_in_group].flatten())
            output.copy_(by_rank.view_as(output))

        with patch.object(torch.distributed, "all_gather_into_tensor", side_effect=gather):
            for rank in range(world_size):
                self.group.rank_in_group = rank
                outputs = run_vision_sp(self.visual, self.pixels, self.grids, 2, self.group)
                self.assertEqual([len(x) for x in outputs], [2, 3])
                torch.testing.assert_close(torch.cat(outputs).flatten(), self.pixels.flatten())
                args = attention.call_args.kwargs
                self.assertIs(args["key"], full)
                self.assertIs(args["value"], full)
                expected_offsets = torch.tensor([0, 8 // world_size, 20 // world_size], dtype=torch.int32)
                torch.testing.assert_close(args["cu_seqlens"], expected_offsets)

    def test_single_rank_runs_locally(self):
        self.group.world_size = 1
        self.group.ranks = [4]
        self.visual.return_value = self.pixels.view(5, 4)
        with (
            patch.object(torch.distributed, "broadcast") as send,
            patch.object(torch.distributed, "all_gather_into_tensor") as gather,
        ):
            outputs = run_vision_sp(self.visual, self.pixels, self.grids, 1, self.group, prefer_whole_images=True)
        self.visual.assert_called_once_with(self.pixels, grid_thw=self.grids)
        torch.testing.assert_close(outputs, self.visual.return_value.split([2, 3]))
        send.assert_not_called()
        gather.assert_not_called()

    def test_whole_image_config_is_opt_in(self):
        vc = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2))
        sparse = SimpleNamespace(enabled=False)
        for options, expected in (({}, False), ({"vision_sp_prefer_whole_images": True}, True)):
            vc.additional_config = {"vision_sp_min_tokens": 128, **options}
            config = AscendConfig(sparse_kv_offload_config=sparse, **vc.additional_config)
            with (
                self.subTest(options=options),
                patch("vllm_ascend.ascend_config.init_ascend_config", return_value=config),
            ):
                self.assertEqual(get_vision_sp_settings(vc), (128, expected))
                self.assertEqual(get_vision_sp_min_tokens(vc), 128)
        vc.parallel_config.tensor_parallel_size = 1
        self.assertEqual(get_vision_sp_settings(vc), (0, False))
        with self.assertRaisesRegex(ValueError, "vision_sp_prefer_whole_images"):
            AscendConfig(sparse_kv_offload_config=sparse, vision_sp_prefer_whole_images="false")
        with self.assertRaisesRegex(ValueError, "positive vision_sp_min_tokens"):
            AscendConfig(sparse_kv_offload_config=sparse, vision_sp_prefer_whole_images=True).derive_and_validate(vc)

    def test_whole_images_restore_order_and_remove_padding(self):
        grids = [[1, 2, 4], [1, 4, 4], [1, 2, 6]]
        pixels = torch.arange(36).reshape(-1, 1)
        a, b, c = pixels.view(-1, 4).split([2, 4, 3])
        # Rank 0 gets B and a padding row. Rank 1 gets C followed by A.
        gathered = torch.cat([b, torch.full_like(b[:1], -1), c, a])
        self.visual.spatial_merge_size = 2
        self.visual.side_effect = lambda x, grids: x.view(-1, 4)
        for rank, local in enumerate((b, torch.cat([c, a]))):
            self.group.rank_in_group = rank
            with (
                self.subTest(rank=rank),
                patch.object(vision, "get_tensor_model_parallel_world_size", return_value=2),
                patch.object(vision, "get_tensor_model_parallel_rank", return_value=rank),
                patch.object(vision, "tensor_model_parallel_all_gather", return_value=gathered) as gather,
                patch.object(torch.distributed, "broadcast") as send,
            ):
                outputs = run_vision_sp(self.visual, pixels, grids, 128, self.group, prefer_whole_images=True)
                torch.testing.assert_close(outputs, (a, b, c))
                gather.assert_called_once()
                torch.testing.assert_close(gather.call_args.args[0][: len(local)], local)
                send.assert_not_called()

    def test_whole_image_routing_preserves_existing_paths(self):
        for tp in (2, 3, 4):
            self.group.world_size = tp
            self.group.ranks = list(range(tp))
            for extra, threshold, enabled, expected in (
                (0, 1, False, "queries"),
                (0, 128, False, "broadcast"),
                (0, 1, True, "images"),
                (0, 128, True, "images"),
                (1, 128, True, "broadcast"),
            ):
                grids = [[1, 2, 12]] * (tp - 1) + [[1, 2, 12 + 2 * extra]]
                pixels = torch.arange(24 * tp + 4 * extra).reshape(-1, 1)
                self.visual.return_value = pixels.view(-1, 4)
                with (
                    self.subTest(tp=tp, threshold=threshold, expected=expected),
                    patch("vllm_ascend.models.qwen4_exp.vision_sp.run_dp_sharded_mrope_vision_model") as whole,
                    patch.object(torch.distributed, "broadcast") as send,
                ):
                    run_vision_sp(self.visual, pixels, grids, threshold, self.group, prefer_whole_images=enabled)
                    self.assertEqual(whole.called, expected == "images")
                    self.assertEqual(send.called, expected == "broadcast")
                    self.assertEqual(self.visual.called, expected != "images")
                    self.visual.reset_mock()

    def test_indivisible_image_falls_back_even_when_batch_divides_evenly(self):
        # 24 total patches divide by 3, but neither image (8 and 16) does.
        self.group.world_size = 3
        self.group.ranks = [4, 5, 6]
        pixels = torch.arange(24).view(24, 1)
        grids = [[1, 2, 4], [1, 2, 8]]
        self.visual.return_value = pixels.view(6, 4)

        def broadcast(output, src, group):
            self.assertEqual(src, 4)
            self.assertIs(group, self.group.device_group)
            if self.group.rank_in_group:
                output.copy_(self.visual.return_value)

        with patch.object(torch.distributed, "broadcast", side_effect=broadcast) as send:
            for rank in range(3):
                self.group.rank_in_group = rank
                outputs = run_vision_sp(self.visual, pixels, grids, 1, self.group)
                torch.testing.assert_close(outputs, self.visual.return_value.split([2, 4]))
        self.assertEqual(send.call_count, 3)
        self.visual.assert_called_once_with(pixels, grid_thw=grids)

    def test_mixed_batch_only_runs_on_leader_even_after_failed_split(self):
        # An exception must not leave the next single-rank forward waiting for a gather.
        self.visual.side_effect = RuntimeError("failed layer")
        with self.assertRaisesRegex(RuntimeError, "failed layer"):
            run_vision_sp(self.visual, self.pixels, self.grids, 1, self.group)
        self.visual.reset_mock()
        layer = _QueryParallelAttention(Mock(side_effect=lambda query, **kwargs: query))
        self.visual.side_effect = lambda x, **kwargs: layer(query=x, key=x, value=x).view(5, 4)

        def broadcast(output, src, group):
            self.assertEqual(src, 4)
            self.assertIs(group, self.group.device_group)
            if self.group.rank_in_group:
                output.copy_(self.pixels.view_as(output))

        with patch.object(torch.distributed, "broadcast", side_effect=broadcast) as send:
            for rank in (0, 1):
                self.group.rank_in_group = rank
                outputs = run_vision_sp(self.visual, self.pixels, self.grids, 3, self.group)
                torch.testing.assert_close(torch.cat(outputs).flatten(), self.pixels.flatten())
            self.assertEqual(send.call_count, 2)
        self.visual.assert_called_once_with(self.pixels, grid_thw=self.grids)

    def test_invalid_threshold_or_incompatible_producer(self):
        for value in (-1, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "vision_sp_min_tokens"):
                AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False), vision_sp_min_tokens=value)
        ec = Mock(is_encode_only=True, ec_connector="ECMooncakeConnector")
        ec.get_from_extra_config.return_value = False
        mm = Mock(mm_encoder_tp_mode="data")
        mm.get_limit_per_prompt.return_value = 0
        vc = SimpleNamespace(
            is_mm_encoder_only=True,
            ec_transfer_config=ec,
            model_config=SimpleNamespace(
                architecture="Qwen4ExpForConditionalGeneration", multimodal_config=mm, enforce_eager=True
            ),
            compilation_config=SimpleNamespace(compile_mm_encoder=False, cudagraph_mm_encoder=False),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1, prefill_context_parallel_size=1
            ),
        )
        for connector in ("ECMooncakeConnector", "EMoonCakeStoreConnector"):
            for tp in (1, 2, 3, 4, 8):
                with (
                    self.subTest(connector=connector, tp=tp),
                    patch.object(ec, "ec_connector", connector),
                    patch.object(vc.parallel_config, "tensor_parallel_size", tp),
                ):
                    _validate_vision_sp(vc)
        with (
            patch.object(vc.parallel_config, "tensor_parallel_size", 1),
            patch.object(mm, "mm_encoder_tp_mode", "weights"),
        ):
            vc.additional_config = {"vision_sp_min_tokens": 512}
            _validate_vision_sp(vc)
            self.assertEqual(get_vision_sp_min_tokens(vc), 0)
        with (
            patch.object(ec, "get_from_extra_config", return_value=True),
            self.assertRaisesRegex(ValueError, "cross_encoder_cache"),
        ):
            _validate_vision_sp(vc)
        for obj, attr, value in (
            (ec, "ec_connector", "unknown"),
            (ec, "is_encode_only", False),
            (vc.model_config, "enforce_eager", False),
            (vc.parallel_config, "tensor_parallel_size", 0),
            (mm, "mm_encoder_tp_mode", "weights"),
        ):
            with (
                self.subTest(attr=attr),
                patch.object(obj, attr, value),
                self.assertRaisesRegex(ValueError, "vision_sp_min_tokens"),
            ):
                _validate_vision_sp(vc)
