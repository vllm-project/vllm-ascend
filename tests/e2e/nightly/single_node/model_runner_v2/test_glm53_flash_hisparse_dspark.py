# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""GLM-5.3-Flash target FP8 KV and BF16 sliding-window DSpark on eight 950DTs."""

import os
from unittest.mock import patch

import pytest
import torch
from vllm import SamplingParams
from vllm.model_executor.models.interfaces import get_eagle_decoder
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.metrics.reader import Counter

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="requires main2main HiSparse groups")

TARGET = "Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8"
DRAFT = "RedHatAI/GLM-5.3-Flash-speculator.dspark"
DRAFT_REVISION = "738c283a7e860d7dafce5785161466bc556e5cae"
TP_SIZE = 8
NUM_DRAFT_TOKENS = 5
DRAFT_WINDOW = 2048
AUX_LAYERS = (20, 28, 32, 36, 40, 44)
HIDDEN_SIZE = 4096
KPOOL_BLOCK_SIZE = 1152
OUTPUT_TOKENS = 32


def _inspect_draft_cache(worker, hisparse):
    from vllm.v1.kv_cache_interface import KVCacheGroupRole

    runner = worker.model_runner
    cache_config = runner.kv_cache_config
    draft_layers = set(runner.speculator.draft_attn_layer_names)
    assert draft_layers
    seen = set()
    placements = {name: tensor for tensor in cache_config.kv_cache_tensors for name in tensor.layers}
    for group_id, group in enumerate(cache_config.kv_cache_groups):
        names = draft_layers.intersection(group.layer_names)
        if not names:
            continue
        assert names == set(group.layer_names)
        assert group.role is KVCacheGroupRole.DEFAULT and not group.host_resident
        assert issubclass(group.manager_cls, SlidingWindowManager)
        assert group.block_size == runner.block_tables.block_sizes[group_id]
        assert group.uses_slot_mapping
        for name in names:
            spec = group.kv_cache_specs[name]
            layer_cache = runner.kv_caches_by_layer[name]
            tensors = layer_cache if isinstance(layer_cache, tuple) else (layer_cache,)
            assert spec.sliding_window == DRAFT_WINDOW
            assert spec.dtype == torch.bfloat16 and tensors
            assert all(tensor.dtype == torch.bfloat16 and tensor.device.type == "npu" for tensor in tensors)
            assert not placements[name].host_resident
            assert placements[name].block_stride >= spec.page_size_bytes
            if hisparse:
                expected_widths = (spec.head_size, spec.head_size_v)
                for tensor, width in zip(tensors, expected_widths, strict=True):
                    assert tensor.shape == (cache_config.num_blocks, spec.block_size, spec.num_kv_heads, width)
                    assert tensor.stride(0) * tensor.element_size() == placements[name].block_stride
        seen.update(names)
    assert seen == draft_layers
    if hisparse:
        assert cache_config.hisparse_host_num_blocks
        assert any(group.role is KVCacheGroupRole.HISPARSE_INDEXER for group in cache_config.kv_cache_groups)


def _install_projection_probe(worker):
    runner = worker.model_runner
    speculator = runner.speculator
    decoder = get_eagle_decoder(runner.model)
    assert decoder is not None and tuple(decoder.aux_hidden_state_layers) == AUX_LAYERS
    projection = speculator.model.model.fc
    draft_config = speculator.vllm_config.speculative_config.draft_model_config.hf_config
    assert tuple(draft_config.eagle_aux_hidden_state_layer_ids) == AUX_LAYERS
    assert tuple(projection.weight.shape) == (HIDDEN_SIZE, len(AUX_LAYERS) * HIDDEN_SIZE)
    widths = []
    captured_layers = []
    worker._flash_dspark_projection_inputs = widths
    worker._flash_dspark_aux_layers = captured_layers
    current_layer = None
    aux_state = decoder._aux_hidden_state

    def track_layer(layer_id):
        def observe(_layer, _args, _output):
            nonlocal current_layer
            current_layer = layer_id

        return observe

    for layer_id in AUX_LAYERS:
        decoder.layers[layer_id - 1].register_forward_hook(track_layer(layer_id))

    def capture_aux(*args, **kwargs):
        result = aux_state(*args, **kwargs)
        assert result.ndim == 2 and result.shape[-1] == HIDDEN_SIZE
        if len(captured_layers) < len(AUX_LAYERS):
            captured_layers.append(current_layer)
        return result

    decoder._aux_hidden_state = capture_aux

    def check_input(_projection, args):
        assert args[0].shape[-1] == len(AUX_LAYERS) * HIDDEN_SIZE
        if not widths:
            widths.append(args[0].shape[-1])

    projection.register_forward_pre_hook(check_input)


def _check_projection_probe(worker):
    assert worker._flash_dspark_projection_inputs == [len(AUX_LAYERS) * HIDDEN_SIZE]
    assert tuple(worker._flash_dspark_aux_layers) == AUX_LAYERS


def _counter(runner, name):
    return sum(
        metric.value for metric in runner.model.get_metrics() if metric.name == name and isinstance(metric, Counter)
    )


def _install_rollback_probe(worker):
    from vllm.forward_context import get_forward_context

    from vllm_ascend.attention.indexer_kpool import Glm5NextKPoolIndexerBackend
    from vllm_ascend.models.glm5next.kda import Glm5NextLinearAttention

    runner = worker.model_runner
    sampler = runner.rejection_sampler
    kda = next(layer for layer in runner.model.modules() if isinstance(layer, Glm5NextLinearAttention))
    kpool = next(layer for layer in runner.model.modules() if isinstance(layer, Glm5NextKPoolIndexerBackend))
    propose = runner.speculator.propose
    verify = sampler._verify
    forward_kda = kda._forward_core
    prepare_kpool = kpool._prepare_keypool_state

    def substitute_suffix(*args, **kwargs):
        tokens = propose(*args, **kwargs)
        num_sampled = args[5]
        if not worker._flash_proposed and bool(num_sampled.any()):
            worker._flash_proposed = True
            if worker._flash_replace_suffix:
                tokens[:, worker._flash_keep :] = (tokens[:, worker._flash_keep :] + 1) % 1000
        return tokens

    def count_verification(logits, draft_logits, draft_sampled, pos, cu_num_logits, *args, **kwargs):
        result = verify(logits, draft_logits, draft_sampled, pos, cu_num_logits, *args, **kwargs)
        if worker._flash_completed_verifications < 2:
            rows = cu_num_logits.diff().item()
            if rows > 1:
                assert rows == NUM_DRAFT_TOKENS + 1, (rows, worker._flash_keep)
                assert result[2].item() == worker._flash_keep + 1
                worker._flash_completed_verifications += 1
        return result

    def snapshot_kda(*args, **kwargs):
        if worker._flash_completed_verifications == 1 and "kda" not in worker._flash_cache_rows:
            metadata = get_forward_context().attn_metadata[kda.prefix]
            assert metadata.num_accepted_tokens.item() == worker._flash_keep + 1
            slots = metadata.spec_state_indices_tensor
            if kda.use_recoverssm:
                indices = slots[:, 0]
            else:
                indices = slots[:, worker._flash_keep]
            worker._flash_cache_rows["kda"] = kda.kv_cache[1].index_select(0, indices).cpu()
        return forward_kda(*args, **kwargs)

    def snapshot_kpool(tail, starts, metadata, pool):
        state = prepare_kpool(tail, starts, metadata, pool)
        if worker._flash_completed_verifications == 1 and "kpool" not in worker._flash_cache_rows:
            assert starts.item() == worker._flash_next_position
            size = worker._flash_next_position % pool
            worker._flash_cache_rows["kpool"] = state[1, :size].cpu()
        return state

    runner.speculator.propose = substitute_suffix
    sampler._verify = count_verification
    kda._forward_core = snapshot_kda
    kpool._prepare_keypool_state = snapshot_kpool


def _start_rollback_probe(worker, accepted, replace_suffix, prompt_length):
    worker._flash_keep = accepted
    worker._flash_replace_suffix = replace_suffix
    worker._flash_completed_verifications = 0
    worker._flash_proposed = False
    worker._flash_next_position = prompt_length + accepted + 1
    worker._flash_cache_rows = {}
    runner = worker.model_runner
    rates = torch.arange(NUM_DRAFT_TOKENS, device=runner.device) < accepted
    runner.rejection_sampler.synthetic_conditional_rates = rates.to(torch.float32)


def _compare_rollback_cache(worker, replace_suffix):
    assert worker._flash_completed_verifications == 2
    rows = worker._flash_cache_rows
    assert rows.keys() == {"kda", "kpool"}
    if not replace_suffix:
        worker._flash_cache_reference = rows
        return
    for name, actual in rows.items():
        torch.testing.assert_close(
            actual,
            worker._flash_cache_reference[name],
            rtol=0,
            atol=0,
            msg=lambda details, name=name: f"{name}: {details}",
        )


def _check_rejected_suffix(runner, prompts):
    model = runner.model
    model.collective_rpc(_install_rollback_probe)
    params = SamplingParams(temperature=0, max_tokens=2 * NUM_DRAFT_TOKENS + 3, logprobs=1, ignore_eos=True)
    for prompt in prompts:
        prompt_length = len(prompt["prompt_token_ids"])
        for accepted in range(NUM_DRAFT_TOKENS + 1):
            results = []
            next_step = accepted + 2
            for replace_suffix in (False, True):
                model.collective_rpc(_start_rollback_probe, args=(accepted, replace_suffix, prompt_length))
                (output,) = model.generate([prompt], params, use_tqdm=False)
                model.collective_rpc(_compare_rollback_cache, args=(replace_suffix,))
                completion = output.outputs[0]
                tokens = completion.token_ids[: next_step + 1]
                results.append((tokens, completion.logprobs[next_step][tokens[-1]].logprob))
            assert results[0] == results[1], (accepted, prompt_length, results)


def _install_cold_row_probe(worker):
    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps

    gather = HiSparseNPUOps._gather
    worker._flash_cold_row_bytes = 0

    def compare(self, host_cache, hot_cache, source, destination, counts, mask, state, attention, attention_block):
        gather(self, host_cache, hot_cache, source, destination, counts, mask, state, attention, attention_block)
        if worker._flash_cold_row_bytes:
            return
        if counts is not None:
            rows = counts.nonzero()
            if not rows.numel():
                return
            row, column = int(rows[0, 0]), 0
        else:
            misses = mask.nonzero()
            if not misses.numel():
                return
            row, column = misses[0].tolist()
        source_row = int(source[row, column])
        hot_block, hot_row = divmod(int(destination[row, column]), hot_cache.size(1))
        expected = host_cache[source_row].view(torch.uint8)
        actual = hot_cache[hot_block, hot_row].view(torch.uint8).cpu()
        assert actual.numel() == expected.numel() == 528
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        worker._flash_cold_row_bytes = actual.numel()

    HiSparseNPUOps._gather = compare


def _read_cold_transfer(worker):
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    connector = get_kv_transfer_group().connector_worker
    device_bytes = 0
    for runtime in connector.leader_runtimes:
        group = runtime.index_group
        # The Prometheus snapshot is sampled every 2,000 worker steps.
        device_bytes += int(group.swap_stats[1]) * group.stats_row_bytes
    return device_bytes, worker._flash_cold_row_bytes


def _install_graph_probe(worker):
    manager = worker.model_runner.cudagraph_manager
    assert manager.cudagraph_mode.is_valid_runtime_mode()
    assert manager.cudagraph_mode.has_piecewise_cudagraphs()
    dispatch = manager.dispatch
    worker._flash_graph_padding = set()

    def observe(num_reqs, num_tokens, *args, **kwargs):
        descriptor = dispatch(num_reqs, num_tokens, *args, **kwargs)
        if descriptor.cg_mode.has_piecewise_cudagraphs() and descriptor.num_tokens > num_tokens:
            worker._flash_graph_padding.add((num_tokens, descriptor.num_tokens))
        return descriptor

    manager.dispatch = observe


def _read_graph_padding(worker):
    return sorted(worker._flash_graph_padding)


def _check_prefix_hit(runner, prompts, params):
    prefix_length = 2 * KPOOL_BLOCK_SIZE + 6
    shared_prompts = [{"prompt_token_ids": (prompt["prompt_token_ids"] * 3)[:prefix_length]} for prompt in prompts[:2]]
    fresh = runner.model.generate(shared_prompts, params, use_tqdm=False)
    cached = runner.model.generate(shared_prompts, params, use_tqdm=False)
    for before, after in zip(fresh, cached, strict=True):
        assert after.outputs[0].token_ids == before.outputs[0].token_ids
        assert (after.num_cached_tokens or 0) >= KPOOL_BLOCK_SIZE, after.num_cached_tokens
    print(f"Prefix reuse validated {[output.num_cached_tokens for output in cached]} tokens per request")


def _check_cold_prefix(runner):
    from vllm.v1.hisparse.coordinator import get_hisparse_coordinator

    model = runner.model
    seed = model.get_tokenizer().encode("Record the experimental observations and report each uncertainty. ")
    length = 3 * KPOOL_BLOCK_SIZE + 3
    prompt = {"prompt_token_ids": (seed * ((length + len(seed) - 1) // len(seed)))[:length]}
    params = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True)
    (reference,) = model.generate([prompt], params, use_tqdm=False)
    (warm,) = model.generate([prompt], params, use_tqdm=False)
    assert (warm.num_cached_tokens or 0) >= KPOOL_BLOCK_SIZE, warm.num_cached_tokens
    engine_core = model.llm_engine.engine_core.engine_core
    coordinator = get_hisparse_coordinator(engine_core.scheduler.kv_cache_manager)
    # Evict only the device copies. Keep the published Host pages and the
    # ordinary prefix groups so the next request exercises a real Host hit.
    assert coordinator.copies
    for host_hash in tuple(coordinator.copies):
        coordinator._drop_copy(host_hash)
    model.collective_rpc(_install_cold_row_probe)
    before = model.collective_rpc(_read_cold_transfer)
    (cold,) = model.generate([prompt], params, use_tqdm=False)
    after = model.collective_rpc(_read_cold_transfer)
    assert cold.num_cached_tokens == warm.num_cached_tokens, (cold.num_cached_tokens, warm.num_cached_tokens)
    assert reference.outputs[0].token_ids == warm.outputs[0].token_ids == cold.outputs[0].token_ids
    restored = [end - start for (start, _), (end, _) in zip(before, after, strict=True)]
    checks = [row_bytes for _, row_bytes in after]
    assert all(device_bytes > 0 for device_bytes in restored), (restored, checks)
    assert all(size == 528 for size in checks), checks
    print(f"Cold prefix matched {cold.num_cached_tokens} tokens; H2D per rank {restored}; 528B row checks passed")


@patch.dict(os.environ, {"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"})
def _run_greedy(
    target,
    draft,
    hisparse,
    *,
    quantization="ascend",
    verify_rollback=False,
    verify_prefix=False,
    verify_cold=False,
    verify_graph=False,
):
    attention = {"indexer_kv_dtype": "fp8"}
    transfer = None
    if hisparse:
        attention["hisparse_config"] = {}
        if verify_cold:
            attention["hisparse_config"]["eager_host_mirror"] = False
        transfer = {
            "kv_connector": "HiSparseConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"host_pool_gib": 8},
        }
    with VllmRunner(
        target,
        enforce_eager=not verify_graph,
        tensor_parallel_size=TP_SIZE,
        enable_expert_parallel=True,
        quantization=quantization,
        kv_cache_dtype="fp8",
        attention_config=attention,
        kv_transfer_config=transfer,
        max_model_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
        disable_log_stats=False,
        enable_prefix_caching=not verify_rollback,
        logprobs_mode="raw_logits" if verify_rollback else "raw_logprobs",
        compilation_config={"cudagraph_mode": "PIECEWISE", "cudagraph_capture_sizes": [6, 12, 24]}
        if verify_graph
        else None,
        limit_mm_per_prompt={"image": 0, "video": 0},
        generation_config="vllm",
        speculative_config={
            "method": "dspark",
            "model": draft,
            "revision": DRAFT_REVISION,
            "num_speculative_tokens": NUM_DRAFT_TOKENS,
            "kv_cache_dtype": "auto",
            "enable_adaptive_verification": False,
            "enforce_eager": not verify_graph,
        },
    ) as runner:
        runner.model.collective_rpc(_inspect_draft_cache, args=(hisparse,))
        if verify_graph:
            runner.model.collective_rpc(_install_graph_probe)
        else:
            runner.model.collective_rpc(_install_projection_probe)
        tokenizer = runner.model.get_tokenizer()
        prompts = []
        for i in range(4):
            token_ids = tokenizer.encode(
                f"Case {i}. Explain the observations in this experiment. ", add_special_tokens=False
            )
            length = KPOOL_BLOCK_SIZE - 2 + i
            repeats = (length + len(token_ids) - 1) // len(token_ids)
            prompts.append({"prompt_token_ids": (token_ids * repeats)[:length]})
        params = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True)
        drafts_before = _counter(runner, "vllm:spec_decode_num_drafts")
        outputs = runner.model.generate(prompts, params, use_tqdm=False)
        assert _counter(runner, "vllm:spec_decode_num_drafts") > drafts_before
        if not verify_graph:
            runner.model.collective_rpc(_check_projection_probe)
        token_ids = [list(output.outputs[0].token_ids) for output in outputs]
        assert all(len(ids) == OUTPUT_TOKENS for ids in token_ids)
        if verify_rollback:
            _check_rejected_suffix(runner, prompts)
        if verify_prefix:
            _check_prefix_hit(runner, prompts, params)
        if verify_cold:
            _check_cold_prefix(runner)
        if verify_graph:
            runner.model.generate(prompts[:3], params, use_tqdm=False)
            padding = runner.model.collective_rpc(_read_graph_padding)
            assert all(rank for rank in padding)
            print(f"PIECEWISE graph padding (real, captured tokens) per rank: {padding}")
        return token_ids


@pytest.mark.e2e_model(TARGET)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_hisparse_dspark_greedy_tokens():
    if torch.npu.device_count() != TP_SIZE:
        pytest.skip("Requires eight Ascend NPUs")
    if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
        pytest.skip("Requires 950DT")
    baseline = _run_greedy(TARGET, DRAFT, hisparse=False)
    assert _run_greedy(TARGET, DRAFT, hisparse=True, verify_prefix=True) == baseline


@pytest.mark.e2e_model(TARGET)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_hisparse_dspark_ignores_rejected_draft_suffix():
    if torch.npu.device_count() != TP_SIZE:
        pytest.skip("Requires eight Ascend NPUs")
    if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.FP8_OPTIMIZED:
        pytest.skip("Requires 950DT")
    _run_greedy(TARGET, DRAFT, hisparse=True, verify_rollback=True)
