# SPDX-License-Identifier: Apache-2.0
"""A5 hardware regressions; CPU UTs maintain configuration and lifecycle boundaries."""

import gc
import json
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypedDict

import pytest
import torch
import torch_npu
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig
from vllm import LLM, SamplingParams
from vllm.config import VllmConfig, set_current_vllm_config

from vllm_ascend.distributed.expert_transfer import expert_offload_method
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import (
    ExpertOffloadManager,
    HostExpertStore,
    LayerOffloadBinding,
    MXFPExpertAdapter,
)
from vllm_ascend.distributed.expert_transfer.expert_offload_method import ExpertOffloadMoEMethod
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import ExpertMapBuffer, get_manager
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy
from vllm_ascend.distributed.expert_transfer.vmm_graph import VMMWeights
from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import (
    AscendW4A8MXFPDSDynamicFusedMoEMethod,
    maybe_normalize_mxfp_scale_layout,
)
from vllm_ascend.utils import is_950

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

pytestmark = pytest.mark.skipif(not is_950(), reason="A5 MXFP4 expert offload requires Ascend 950")
NUM_EXPERTS = 6
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 256
GROUP_SIZE = 32


@pytest.fixture
def expert_bundle(monkeypatch, request):
    num_experts = getattr(request, "param", NUM_EXPERTS)
    generator = torch.Generator().manual_seed(0)
    tensors = {
        "w13_weight": torch.randint(
            256, (num_experts, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2), dtype=torch.uint8, generator=generator
        ),
        "w2_weight": torch.randint(
            256, (num_experts, HIDDEN_SIZE, INTERMEDIATE_SIZE // 2), dtype=torch.uint8, generator=generator
        ),
        "w13_weight_scale": torch.full(
            (num_experts, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // GROUP_SIZE), 127, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
        "w2_weight_scale": torch.full(
            (num_experts, HIDDEN_SIZE, INTERMEDIATE_SIZE // GROUP_SIZE), 127, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
    }
    layer = SimpleNamespace(
        local_num_experts=num_experts,
        layer_name="test.experts",
        weight_loader=lambda *args, **kwargs: True,
        **{name: torch.nn.Parameter(tensor, requires_grad=False) for name, tensor in tensors.items()},
    )
    store = HostExpertStore(layer, MXFPExpertAdapter.tensor_names)
    store.copy_from_layer(layer)
    # These standalone grouped GEMMs do not initialize the distributed MegaMoE runtime.
    monkeypatch.setattr("vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4.use_cann_megamoe", lambda _config: False)
    # Exercise the real post-processing without constructing a complete model.
    scheme = object.__new__(AscendW4A8MXFPDSDynamicFusedMoEMethod)
    scheme.group_size = GROUP_SIZE
    scheme.use_expert_weight_list = False
    with set_current_vllm_config(VllmConfig()):
        yield MXFPExpertAdapter(SimpleNamespace(activation="silu"), scheme), store


def _gemm(x, weight, scale, counts):
    quantized, token_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    token_scale = maybe_normalize_mxfp_scale_layout(token_scale)
    return torch_npu.npu_grouped_matmul(
        x=[quantized],
        weight=[weight],
        scale=None,
        antiquant_scale=[scale],
        per_token_scale=[token_scale],
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        split_item=2,
        group_type=0,
        group_list=torch.as_tensor(counts, dtype=torch.int64, device=x.device),
        group_list_type=0,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
        output_dtype=torch.bfloat16,
    )[0]


@torch.inference_mode()
def _setup_binding(expert_bundle, slots, *, top_k=1, routes=2):
    adapter, store = expert_bundle
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    manager = ExpertOffloadManager()
    manager.device = device
    manager.graph_load_stream = torch.npu.Stream(device=device)
    resident = adapter.load_experts(store, range(slots), device)
    binding = object.__new__(LayerOffloadBinding)
    binding.__dict__.update(
        manager=manager,
        adapter=adapter,
        host_store=store,
        resident=resident,
        slot_to_expert=tuple(range(slots)),
        num_experts=store.num_experts,
        num_slots=slots,
        top_k=top_k,
        layer_name="test",
        lrc=LRCExpertCachePolicy(num_layers=1, num_experts=store.num_experts, cache_size=slots, topk=top_k),
        topk_weights_cpu=torch.empty(routes, dtype=torch.float32, device="cpu", pin_memory=True),
        observation_tokens_cpu=torch.empty(1, dtype=torch.int32, device="cpu", pin_memory=True),
        cache_stats_log_interval=0,
        device=device,
        topk_ids_cpu=torch.empty(routes, dtype=torch.int32, device="cpu", pin_memory=True),
        mapping=ExpertMapBuffer(store.num_experts, device),
    )
    manager.bindings["test"] = binding
    manager.observation_tokens = torch.zeros(1, dtype=torch.int32, device=device)
    full = adapter.load_experts(store, range(store.num_experts), device)
    store.convert_to_native_layout(adapter, device)

    return binding, full


@torch.inference_mode()
def test_acl_graph_replay_updates_nz_slots(expert_bundle, monkeypatch):
    binding, full = _setup_binding(expert_bundle, 2)
    adapter, manager, device, resident = binding.adapter, binding.manager, binding.device, binding.resident
    ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
    x = torch.randn(1, HIDDEN_SIZE, generator=torch.Generator().manual_seed(7)).to(device, dtype=torch.bfloat16)

    def forbidden_conversion(*args):
        raise AssertionError("graph replay must not format-cast")

    monkeypatch.setattr(adapter.quant_scheme, "process_weights_after_loading", forbidden_conversion)
    pointers = {name: tensor.data_ptr() for name, tensor in resident.items()}
    capture_stream = torch.npu.Stream(device=device)
    with torch.npu.stream(capture_stream):
        manager.capture_stream(None)

    try:
        # Initialize kernel/workspace paths before capture.
        _gemm(x, resident["w13_weight"], resident["w13_weight_scale"], [1, 1])
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=capture_stream):
            physical = binding.prepare_graph(ids, torch.ones_like(ids, dtype=torch.float32))
            counts = (torch.arange(2, device=device) >= physical.reshape(-1)[0]).to(torch.int64)
            gate, up = _gemm(x, resident["w13_weight"], resident["w13_weight_scale"], counts).chunk(2, -1)
            hidden = torch.nn.functional.silu(gate) * up
            output = _gemm(hidden, resident["w2_weight"], resident["w2_weight_scale"], counts)
        for expert_id in (5, 3, 1, 4, 5):
            manager.prepare_cache_observation(1, has_prefill=False)
            ids.fill_(expert_id)
            graph.replay()  # Replay on the default stream, not capture_stream.
            torch.npu.current_stream().synchronize()
            expected_counts = [int(i >= expert_id) for i in range(NUM_EXPERTS)]
            gate, up = _gemm(x, full["w13_weight"], full["w13_weight_scale"], expected_counts).chunk(2, -1)
            expected = _gemm(
                torch.nn.functional.silu(gate) * up, full["w2_weight"], full["w2_weight_scale"], expected_counts
            )
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            assert {name: tensor.data_ptr() for name, tensor in resident.items()} == pointers
        assert binding.lrc.layer_step(0) == 5
    finally:
        manager.unsubscribe_graph_streams()


@pytest.mark.parametrize("expert_bundle", [384], indirect=True)
@pytest.mark.parametrize(
    "replay,rows,counts",
    [
        (True, 6, (24, 36)),
        (True, 12, (48, 72, 32)),
        (True, 18, (48, 49, 108, 32)),
        (True, 24, (48, 129, 144, 32)),
        (False, 24, (48, 129, 144, 32)),
    ],
)
@torch.inference_mode()
def test_vmm_decode_batches(expert_bundle, monkeypatch, replay, rows, counts):
    """Compare eager and graph routes with the same full-weight reference."""
    routes = rows * 6
    binding, full = _setup_binding(expert_bundle, 48, top_k=6, routes=routes)
    manager, device = binding.manager, binding.device
    # Even-depth graphs reserve the final layer. Eager can borrow for every layer.
    layer = torch.nn.Module()
    layer._expert_offload_binding = binding
    for name, value in binding.resident.items():
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    layer.moe_config = None
    monkeypatch.setattr(manager, "get_comm", lambda *_: None)
    graph = None
    try:
        if replay:
            last = object.__new__(LayerOffloadBinding)
            last.__dict__.update(binding.__dict__, layer_name="last")
            last.resident = binding.adapter.allocate_weights(binding.host_store, 48, device)
            manager.bindings["last"] = last
            manager.vmm = VMMWeights(manager, {binding: layer, last: torch.nn.Module()}, graph=True)
            assert manager.vmm.last is last
            manager.full_pool.allocate(manager.bindings.values(), prefill=manager.vmm.prefill)
        else:
            manager.initialize(layer)
            assert manager.vmm.last is None
        view = manager.vmm.views[binding]
        x = torch.randn(routes, HIDDEN_SIZE, generator=torch.Generator().manual_seed(7)).to(
            device, dtype=torch.bfloat16
        )
        route_ids = torch.arange(routes, dtype=torch.int32, device=device).view(rows, 6)
        ids = route_ids % 48
        scores = torch.ones_like(ids, dtype=torch.float32)
        experts = torch.arange(384, dtype=torch.int32, device=device).view(-1, 1)

        def apply(weights, indices):
            indices = indices.flatten()
            order = indices.argsort()
            counts = (experts[: len(weights["w13_weight"])] >= indices).sum(dim=1, dtype=torch.int64)
            gate, up = _gemm(x[order], weights["w13_weight"], weights["w13_weight_scale"], counts).chunk(2, -1)
            hidden = torch.nn.functional.silu(gate) * up
            result = _gemm(hidden, weights["w2_weight"], weights["w2_weight_scale"], counts)
            return result[order.argsort()]

        if replay:
            stream = torch.npu.Stream(device=device)
            with torch.npu.stream(stream):
                manager.capture_stream(None)
            apply(full, ids)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                output = apply(view, binding.prepare_graph(ids, scores))
        for count in counts:
            manager.prepare_cache_observation(rows, has_prefill=False)
            ids.copy_(route_ids % count)
            if replay:
                graph.replay()
            else:
                weights, mapped_ids, _, _ = binding.prepare(layer, ids, scores)
                if count > binding.num_slots:
                    assert weights.w13_weight is view["w13_weight"]
                output = apply(vars(weights), mapped_ids)
            torch.npu.synchronize()
            torch.testing.assert_close(output, apply(full, ids), rtol=0, atol=0)
            # Only misses beyond the resident prefix should occupy scratch slots.
            mapped = binding.mapping.host_map[:count]
            assert (mapped >= 0).all()
            assert (mapped >= binding.num_slots).sum().item() == max(0, count - binding.num_slots)
        if rows == 24:
            # A non-captured eager batch can reuse the same mapping after replay.
            ids.copy_((route_ids + 192) % 384)
            weights, mapped_ids, _, _ = binding.prepare(layer, ids, scores)
            assert weights.w13_weight is view["w13_weight"]
            expected = apply(full, ids)
            torch.testing.assert_close(apply(vars(weights), mapped_ids), expected, rtol=0, atol=0)
            manager.has_prefill = True
            restored, _ = manager.full_pool.load_layer(binding)
            torch.testing.assert_close(apply(restored, ids), expected, rtol=0, atol=0)
    finally:
        if graph is not None:
            torch.npu.synchronize(device)
            del graph
        manager.shutdown()


@pytest.mark.parametrize("rows", [2, 3])
@torch.inference_mode()
def test_eager_overflow_without_vmm_uses_full_layer(expert_bundle, monkeypatch, rows):
    binding, full_weights = _setup_binding(expert_bundle, 1)
    manager, device = binding.manager, binding.device
    manager.full_pool.allocate(manager.bindings.values())
    manager.prepare_cache_observation(rows, has_prefill=False)
    monkeypatch.setattr(manager, "get_comm", lambda *_: None)
    monkeypatch.setattr(expert_offload_method, "_EXTRA_CTX", SimpleNamespace(moe_comm_method=None))
    layer = SimpleNamespace(
        _expert_offload_binding=binding, moe_config=None, ascend_pertoken_scale=None, ascend_mc2_mask=None
    )
    x = torch.randn(rows, HIDDEN_SIZE, generator=torch.Generator().manual_seed(7)).to(device, dtype=torch.bfloat16)
    weights = torch.ones((rows, 1), device=device, dtype=x.dtype)
    ids = torch.arange(1, rows + 1, device=device, dtype=torch.int32).view(-1, 1)

    def apply_mxfp(layer, x, topk_weights, topk_ids, **_kwargs):
        # Overflow must keep the whole batch and its original expert IDs.
        assert topk_ids is ids and x.shape[0] == rows
        assert layer.w13_weight.shape[0] == binding.num_experts
        experts = torch.arange(layer.w13_weight.shape[0], device=x.device).unsqueeze(1)
        counts = (experts >= topk_ids.reshape(1, -1)).sum(dim=1)
        gate, up = _gemm(x, layer.w13_weight, layer.w13_weight_scale, counts).chunk(2, -1)
        hidden = torch.nn.functional.silu(gate) * up
        output = _gemm(hidden, layer.w2_weight, layer.w2_weight_scale, counts)
        return FusedExpertsResult(routed_out=output * topk_weights)

    method = object.__new__(ExpertOffloadMoEMethod)
    method.quant_method = SimpleNamespace(apply=apply_mxfp)
    expected = apply_mxfp(SimpleNamespace(**full_weights), x, weights, ids).routed_out
    actual = method.apply(layer, x, weights, ids).routed_out
    assert manager.full_pool.owners == [binding, None]
    assert binding.slot_to_expert == (0,)
    assert binding.lrc.layer_step(0) == rows
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class _ExpertOffloadAudit(TypedDict):
    steps: list[dict[str, bool | int | str]]
    replays: int
    prefetches: int
    prefetch_after_replay: int


class ExpertOffloadAuditWorker:
    # vLLM installs extension methods on its worker instance.
    model_runner: "NPUModelRunner"

    def expert_offload_test_audit(self, action):
        """Inspect a real worker, and observe dispatch without changing its decisions."""
        runner = self.model_runner
        manager = get_manager(runner.model)
        assert manager is not None
        if action == "count_borrows":
            pool = manager.full_pool
            borrow = pool.borrow
            pool.test_borrows = 0

            def observed_borrow(*args, **kwargs):
                result = borrow(*args, **kwargs)
                pool.test_borrows += 1
                return result

            pool.borrow = observed_borrow
            return 0
        if action == "borrows":
            return manager.full_pool.test_borrows
        if action == "install":
            assert manager.vmm is not None
            audit: _ExpertOffloadAudit = {"steps": [], "replays": 0, "prefetches": 0, "prefetch_after_replay": 0}
            runner._expert_offload_test_audit = audit
            pool = manager.full_pool
            assert len(pool.buffers) == 2
            load_buffer = pool._load

            def observed_prefetch(binding, slot, *, stream=None):
                if stream is not None:
                    audit["prefetches"] += 1
                    if audit["replays"]:
                        audit["prefetch_after_replay"] += 1
                return load_buffer(binding, slot, stream=stream)

            pool._load = observed_prefetch
            prepare = runner._prepare_inputs_impl

            def observed_prepare(scheduler_output, batch_req_state, batch_desc):
                audit["steps"].append(
                    {
                        "prefill": bool(batch_req_state.has_prefill),
                        "tokens": int(batch_desc.num_tokens),
                        "real": int(batch_req_state.num_tokens),
                        "mode": batch_desc.cg_mode.name,
                    }
                )
                return prepare(scheduler_output, batch_req_state, batch_desc)

            runner._prepare_inputs_impl = observed_prepare
            replay = runner.cudagraph_manager.run_fullgraph

            def observed_replay(*args, **kwargs):
                audit["replays"] += 1
                return replay(*args, **kwargs)

            runner.cudagraph_manager.run_fullgraph = observed_replay
        audit = runner._expert_offload_test_audit
        bindings = tuple(manager.bindings.values())
        snapshot = {
            "steps": list(audit["steps"]),
            "replays": audit["replays"],
            "prefetches": audit["prefetches"],
            "prefetch_after_replay": audit["prefetch_after_replay"],
            "pool_addresses": [
                {name: tensor.data_ptr() for name, tensor in buffer.items()} for buffer in manager.full_pool.buffers
            ],
            "capture_sizes": sorted(
                {desc.num_tokens for descs in runner.cudagraph_manager._capture_descs.values() for desc in descs}
            ),
            "layer_names": [binding.layer_name for binding in bindings],
            "loaded": all(binding.host_store.prepared for binding in bindings),
            "policy_steps": {binding.layer_name: binding.lrc.layer_step(0) for binding in bindings},
            "addresses": {
                binding.layer_name: {name: tensor.data_ptr() for name, tensor in binding.resident.items()}
                for binding in bindings
            },
        }
        if action == "close":
            runner.shutdown()
            snapshot["released"] = (
                get_manager(getattr(runner, "model", None)) is None and runner.cudagraph_manager is None
            )
        return snapshot


@pytest.fixture(autouse=True)
def use_mrv2(monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    """Write ordinary HF shards with real packed MXFP weights and E8M0 scales."""
    root = tmp_path_factory.mktemp("mxfp4-qwen3-moe")
    hidden, intermediate, experts, layers, vocab = 256, 256, 8, 3, 256
    config = Qwen3MoeConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=512,
        moe_intermediate_size=intermediate,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=experts,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        architectures=["Qwen3MoeForCausalLM"],
        quantization_config={"quant_method": "ascend", "model_quant_type": "W4A8_MXFP"},
    )
    config.save_pretrained(root)
    generator = torch.Generator().manual_seed(17)
    weights = {}

    def floating(name, shape, *, norm=False):
        weights[name] = (
            torch.ones(shape, dtype=torch.bfloat16)
            if norm
            else (torch.randn(shape, generator=generator) * 0.02).to(torch.bfloat16)
        )

    floating("model.embed_tokens.weight", (vocab, hidden))
    floating("model.norm.weight", (hidden,), norm=True)
    floating("lm_head.weight", (vocab, hidden))
    description = {"group_size": 32, "model_quant_type": "W4A8_MXFP"}
    for index in range(layers):
        prefix = f"model.layers.{index}"
        for name in ("input_layernorm", "post_attention_layernorm"):
            floating(f"{prefix}.{name}.weight", (hidden,), norm=True)
        for name, output in (("q_proj", hidden), ("k_proj", 128), ("v_proj", 128), ("o_proj", hidden)):
            floating(f"{prefix}.self_attn.{name}.weight", (output, hidden))
        for name in ("q_norm", "k_norm"):
            floating(f"{prefix}.self_attn.{name}.weight", (64,), norm=True)
        floating(f"{prefix}.mlp.gate.weight", (experts, hidden))
        for expert in range(experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                output, inputs = (hidden, intermediate) if projection == "down_proj" else (intermediate, hidden)
                name = f"{prefix}.mlp.experts.{expert}.{projection}"
                weights[name + ".weight"] = torch.randint(
                    0, 256, (output, inputs // 2), dtype=torch.uint8, generator=generator
                )
                weights[name + ".weight_scale"] = torch.full((output, inputs // 32), 123, dtype=torch.uint8)
                description[name + ".weight"] = "W4A8_MXFP"
    for name in weights:
        if name.endswith(".weight"):
            description.setdefault(name, "FLOAT")
    save_file(weights, root / "model.safetensors", metadata={"format": "pt"})
    (root / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")
    return str(root)


def _stop(llm):
    llm.llm_engine.engine_core.shutdown()
    gc.collect()
    torch.npu.empty_cache()


def _generate_batches(llm, batches):
    sampling = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=1)
    result = []
    for batch in batches:
        outputs = llm.generate([{"prompt_token_ids": tokens} for tokens in batch], sampling, use_tqdm=False)
        for output in outputs:
            completion = output.outputs[0]
            logprobs = [entry[token].logprob for token, entry in zip(completion.token_ids, completion.logprobs)]
            assert all(math.isfinite(value) for value in logprobs)
            result.append((list(completion.token_ids), logprobs))
    return result


def test_checkpoint_prefill_async_vmm_decode_and_cleanup(tiny_checkpoint):
    """A different model name must pass the same loader/layout contract end to end."""
    prompts = [[2 + (offset + index) % 200 for index in range(40)] for offset in range(3)]
    batches = [[prompts[0]], prompts[:2], prompts, [prompts[1]]]
    common = dict(
        model=tiny_checkpoint,
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.ExpertOffloadAuditWorker",
        dtype="bfloat16",
        quantization="ascend",
        async_scheduling=True,
        max_model_len=128,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        kv_cache_memory_bytes=32 * 1024 * 1024,
        enable_prefix_caching=False,
        seed=17,
    )
    llm = LLM(
        **common,
        additional_config={"expert_offload_config": {"enabled": True, "num_device_experts": 4}},
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
    )
    try:
        before = llm.collective_rpc("expert_offload_test_audit", args=("install",))[0]
        actual = _generate_batches(llm, batches[:1])
        replayed = llm.collective_rpc("expert_offload_test_audit", args=("snapshot",))[0]
        assert replayed["replays"] > before["replays"]
        actual += _generate_batches(llm, batches[1:])
        after = llm.collective_rpc("expert_offload_test_audit", args=("snapshot",))[0]
        assert before["loaded"] and len(before["layer_names"]) == 3
        assert set(before["capture_sizes"]) == {1, 2, 4}
        assert after["addresses"] == before["addresses"]
        assert len(before["pool_addresses"]) == 2
        assert before["pool_addresses"][0] != before["pool_addresses"][1]
        assert after["pool_addresses"] == before["pool_addresses"]
        assert after["prefetches"] > 0
        assert after["prefetch_after_replay"] > replayed["prefetch_after_replay"]
        assert after["replays"] > 0
        assert all(step == 0 for step in before["policy_steps"].values())
        assert len(after["policy_steps"]) == len(before["layer_names"])
        decode_tokens = sum(step["real"] for step in after["steps"] if not step["prefill"])
        assert set(after["policy_steps"].values()) == {decode_tokens}
        assert any(step["prefill"] for step in after["steps"])
        # Three real tokens use a four-row graph even with only four resident slots and TopK 2.
        assert any(
            not step["prefill"] and step["mode"] == "FULL" and step["real"] == 3 and step["tokens"] == 4
            for step in after["steps"]
        )
        closed = llm.collective_rpc("expert_offload_test_audit", args=("close",))[0]
        assert closed["released"]
    finally:
        _stop(llm)
    reference = LLM(**common, enforce_eager=True)
    try:
        expected = _generate_batches(reference, batches)
    finally:
        _stop(reference)
    _assert_generations_match(actual, expected)

    # Two slots fit one token. A multi-request decode must borrow through
    # a VMM view and the next prefill must safely reuse the same storage.
    borrowed = LLM(
        **common,
        enforce_eager=True,
        additional_config={"expert_offload_config": {"enabled": True, "num_device_experts": 2}},
    )
    try:
        borrowed.collective_rpc("expert_offload_test_audit", args=("count_borrows",))
        actual = _generate_batches(borrowed, batches)
        assert borrowed.collective_rpc("expert_offload_test_audit", args=("borrows",))[0] > 0
    finally:
        _stop(borrowed)
    _assert_generations_match(actual, expected)


def _assert_generations_match(actual, expected):
    assert len(actual) == len(expected)
    for (actual_tokens, actual_logprobs), (expected_tokens, expected_logprobs) in zip(actual, expected):
        assert actual_tokens == expected_tokens
        torch.testing.assert_close(torch.tensor(actual_logprobs), torch.tensor(expected_logprobs), rtol=1e-3, atol=1e-3)
