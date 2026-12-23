# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from functools import partial

import torch
from transformers import AutoProcessor
from vllm.assets.image import ImageAsset

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.worker.encoder_acl_graph import EncoderAclGraphManager
from vllm_ascend.worker.v2.mm_encoder_model_runner import NPUEncoderModelRunner

MODEL = "Qwen/Qwen3.5-9B"
TOKEN_BUDGETS = [256, 1024]


def _check_encoder_outputs(worker, batches):
    runner = worker.model_runner
    assert isinstance(runner, NPUEncoderModelRunner)
    manager = runner.model_state.encoder_runner.cudagraph_manager
    assert isinstance(manager, EncoderAclGraphManager)
    assert manager.is_captured()
    retained = []
    stats = [worker.get_encoder_cudagraph_stats()]
    max_abs_error = 0.0
    with torch.inference_mode():
        for batch in batches:
            kwargs = {key: value.to(runner.device) for key, value in batch.items()}
            actual = manager.execute(kwargs)
            expected = runner.model.embed_multimodal(**kwargs)
            assert len(actual) == len(expected)
            for output, reference in zip(actual, expected):
                assert output.shape == reference.shape
                assert torch.isfinite(output).all() and torch.isfinite(reference).all()
                # Match upstream test_vit_cudagraph's fixed BF16 tolerance:
                # two BF16 ulps at unit scale. Do not tune it to NPU results.
                torch.testing.assert_close(output, reference, rtol=0.016, atol=0.016)
                max_abs_error = max(max_abs_error, (output - reference).abs().max().item())
            for output, snapshot in retained:
                torch.testing.assert_close(output, snapshot, rtol=0, atol=0)
            retained.extend((output, output.clone()) for output in actual)
            stats.append(worker.get_encoder_cudagraph_stats())

    # Small -> large -> small, then an oversized eager fallback, then two
    # differently sized images. Hits/misses count items, not graph launches.
    for before, after, (hits, misses) in zip(stats, stats[1:], [(1, 0), (1, 0), (1, 0), (0, 1), (2, 0)]):
        assert after["graph_hits"] - before["graph_hits"] == hits
        assert after["graph_misses"] - before["graph_misses"] == misses
    return {"stats": stats, "max_abs_error": max_abs_error}


@wait_until_npu_memory_free()
def test_encoder_only_acl_graph_matches_eager(monkeypatch):
    """Startup capture, replay metadata, fallback, and output ownership on NPU."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    processor = AutoProcessor.from_pretrained(MODEL)
    first = ImageAsset("stop_sign").pil_image.convert("RGB")
    second = ImageAsset("cherry_blossom").pil_image.convert("RGB")
    images = [
        [first.resize((224, 224))],
        [second.resize((448, 448))],
        [second.resize((224, 224))],
        [first.resize((672, 672))],
        [first.resize((224, 224)), second.resize((448, 448))],
    ]
    batches = [dict(processor.image_processor(images=batch, do_resize=False, return_tensors="pt")) for batch in images]
    with VllmRunner(
        MODEL,
        dtype="bfloat16",
        mm_encoder_only=True,
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_seqs=2,
        limit_mm_per_prompt={"image": 2, "video": 0},
        compilation_config={
            "cudagraph_mode": "NONE",
            "cudagraph_mm_encoder": True,
            "encoder_cudagraph_token_budgets": TOKEN_BUDGETS,
            "encoder_cudagraph_max_vision_items_per_batch": 2,
        },
    ) as model:
        results = model.model.llm_engine.collective_rpc(partial(_check_encoder_outputs, batches=batches))
    assert len(results) == 1
    assert results[0]["stats"][0]["token_budgets"] == TOKEN_BUDGETS
    print(f"Ascend E-only encoder ACL graph: {results}")
