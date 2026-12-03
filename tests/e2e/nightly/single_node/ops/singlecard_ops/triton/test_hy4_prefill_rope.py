# SPDX-License-Identifier: Apache-2.0

from functools import partial
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.models.hy_v4.nvidia.vl_model import HYV4VLForConditionalGeneration
from vllm.v1.worker.gpu.mm.rope import RopeState

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash.engram_hash import fused_engram_hashes
from vllm_ascend.models.hy_v4_flash.prefill_rope import Hy4PrefillRopeState
from vllm_ascend.worker.v2.block_table import AscendBlockTables
from vllm_ascend.worker.v2.hy4_prefill_inputs import prepare_hy4_prefill_inputs


@pytest.mark.skipif(not is_950(), reason="HY4 Prefill targets Ascend 950")
def test_hy4_linear_rope_matches_position_table():
    import vllm_ascend.patch.worker.patch_uva  # noqa: F401

    device = torch.device("npu")
    capacity, context = 64, 133152
    reference = RopeState(num_dims=3, max_num_reqs=3, max_num_tokens=capacity, max_model_len=context, device=device)
    optimized = Hy4PrefillRopeState(
        RopeState(num_dims=3, max_num_reqs=3, max_num_tokens=capacity, max_model_len=context, device=device)
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            vision_config=SimpleNamespace(
                cat_extra_token=False,
                spatial_merge_size=1,
                spatial_patch_size=1,
                temporal_patch_size=1,
                use_image_newline_token=False,
            ),
            image_start_token_id=21,
            image_end_token_id=22,
            image_token_id=23,
            video_start_token_id=24,
            video_end_token_id=25,
            video_token_id=26,
        )
    )
    media_positions = partial(HYV4VLForConditionalGeneration.get_mrope_input_positions, model)

    def baseline_positions(tokens, features):
        if not features:
            return torch.arange(len(tokens)).repeat(3, 1), 0
        return media_positions(tokens, features)

    model.get_mrope_input_positions = Mock(wraps=baseline_positions)
    text = [7] * 133120
    image = [7, 21, 23, 23, 23, 23, 22, 7, 7, 7]
    video = [7, 24, 21, 26, 26, 26, 26, 22, 21, 26, 26, 26, 26, 22, 25, 7, 7, 7]
    image_features = [SimpleNamespace(data={"image_grid_thw": SimpleNamespace(data=torch.tensor([1, 2, 2]))})]
    video_features = [SimpleNamespace(data={"video_grid_thw": SimpleNamespace(data=torch.tensor([2, 2, 2]))})]
    prompts = [text, image, video]
    features = [[], image_features, video_features]

    def tensors(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    page_size = 128
    pages = (context + page_size - 1) // page_size
    tables = AscendBlockTables([page_size], 3, capacity, [pages], device)
    for req in range(3):
        tables.append_block_ids(req, (list(range(1 + req * pages, 1 + (req + 1) * pages)),), overwrite=True)
    tables.apply_staged_writes()
    states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=torch.full((3, context), 7, dtype=torch.int32, device=device)),
        next_prefill_tokens=torch.empty((1, 3), dtype=torch.int32, device=device),
        prefill_len=SimpleNamespace(),
        num_computed_tokens=SimpleNamespace(),
    )
    buffers = SimpleNamespace(
        input_ids=torch.empty(capacity, dtype=torch.int32, device=device),
        positions=torch.empty(capacity, dtype=torch.int64, device=device),
        seq_lens=torch.empty(3, dtype=torch.int32, device=device),
    )

    def initialize(slot, delta=None):
        reference.init_prefill_positions(slot, model, prompts[slot], features[slot], position_delta=delta)
        calls = model.get_mrope_input_positions.call_count
        staged = optimized.prefill_positions._staged_write_len
        optimized.init_prefill_positions(slot, model, prompts[slot], features[slot], position_delta=delta)
        if not features[slot] and not delta:
            assert model.get_mrope_input_positions.call_count == calls
            assert optimized.prefill_positions._staged_write_len == staged

    def publish_and_compare():
        for rope in (reference, optimized):
            rope.apply_staged_writes()
        torch.testing.assert_close(optimized.prefill_delta.gpu.cpu(), reference.prefill_delta.gpu.cpu())
        for req, prompt in enumerate(prompts):
            actual = optimized.read_prefill_positions(req, len(prompt)).cpu()
            expected = reference.read_prefill_positions(req, len(prompt)).cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def compare_batch(mapping, lengths, computed, *, pure_prefill):
        states.prefill_len.gpu = tensors([len(prompt) for prompt in prompts])
        states.num_computed_tokens.gpu = tensors(computed)
        reqs = tensors(mapping)
        query_starts = tensors([0, *accumulate(lengths)])
        count = sum(lengths)
        batch_positions = torch.cat(
            [
                torch.arange(computed[req], computed[req] + length, dtype=torch.int64, device=device)
                for req, length in zip(mapping, lengths)
            ]
        )
        args = (reqs, query_starts, states.prefill_len.gpu, batch_positions)
        reference.prepare_positions(*args)
        expected = reference.get_positions(count).cpu()
        optimized.prepare_positions(*args)
        torch.testing.assert_close(optimized.get_positions(count).cpu(), expected, rtol=0, atol=0)
        if pure_prefill:
            prepare_hy4_prefill_inputs(
                buffers, states, reqs, query_starts, tables=tables, num_tokens=count, rope=optimized
            )
            torch.testing.assert_close(optimized.get_positions(count).cpu(), expected, rtol=0, atol=0)

        hashes = []
        for rope in (reference, optimized):
            out = torch.empty((1, count, 4), dtype=torch.int32, device=device)
            fused_engram_hashes(
                tensors([7] * count),
                query_starts,
                reqs,
                states.num_computed_tokens.gpu,
                states.all_token_ids.gpu,
                tensors(list(range(32))),
                tensors([[3, 5, 7]]).long(),
                tensors([[[11, 13], [17, 19]]]).long(),
                tensors([[0, 11, 24, 41]]).long(),
                0,
                -1,
                (),
                out,
                max_query_len=max(lengths),
                rope_state=rope,
                prefill_lens=states.prefill_len.gpu,
            )
            hashes.append(out.cpu())
            torch.testing.assert_close(rope.get_positions(count).cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(hashes[0], hashes[1], rtol=0, atol=0)

    for req in range(3):
        initialize(req)
    publish_and_compare()
    compare_batch([0], [1], [0, 0, 0], pure_prefill=True)
    compare_batch([2, 0, 1], [4, 5, 4], [127795, 2, 9], pure_prefill=True)
    compare_batch([1, 0, 2], [2, 7, 2], [127800, 8, 15], pure_prefill=True)  # Text chunks within media requests.
    compare_batch([2, 0, 1], [1, 2, 1], [133118, len(image), len(video)], pure_prefill=False)
    compare_batch([2, 0, 1], [1, 2, 1], [133120, len(image), len(video)], pure_prefill=False)

    prompts[0], features[0] = image, image_features
    prompts[1], features[1] = text, []
    initialize(0)
    initialize(1)
    publish_and_compare()
    compare_batch([1, 0], [3, 2], [4, 128000, 0], pure_prefill=True)

    initialize(1, delta=-2)
    publish_and_compare()
    compare_batch([1], [3], [0, 128000, 0], pure_prefill=True)

    replacement = torch.arange(3 * len(text), dtype=torch.int32, device=device).reshape(3, -1)
    optimized.update_prefill_positions(1, replacement, 5)
    reference.update_prefill_positions(1, replacement, 5)
    publish_and_compare()
    compare_batch([1], [3], [0, 128003, 0], pure_prefill=True)
