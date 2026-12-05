# SPDX-License-Identifier: Apache-2.0
"""A5 hardware regressions; CPU UTs maintain configuration and lifecycle boundaries."""

import gc
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypedDict

import pytest
import torch
import torch_npu
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig
from vllm import LLM, SamplingParams
from vllm.config import VllmConfig, get_current_vllm_config, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType

from vllm_ascend.ascend_config import CpuMoeConfig, ExpertOffloadConfig, init_ascend_config
from vllm_ascend.distributed.expert_transfer.cpu_moe import initialize_cpu_experts
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import (
    ExpertOffloadManager,
    HostExpertStore,
    LayerOffloadBinding,
    MXFPExpertAdapter,
)
from vllm_ascend.distributed.expert_transfer.expert_offload_method import ExpertOffloadMoEMethod
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import ExpertMapBuffer, get_manager
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import (
    AscendW4A8MXFPDSDynamicFusedMoEMethod,
    maybe_normalize_mxfp_scale_layout,
)
from vllm_ascend.utils import bootstrap_custom_op_env, is_950

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

pytestmark = pytest.mark.skipif(not is_950(), reason="A5 MXFP4 expert offload requires Ascend 950")
NUM_EXPERTS = 6
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 512
GROUP_SIZE = 32


@pytest.fixture
def expert_bundle(monkeypatch):
    generator = torch.Generator().manual_seed(0)
    tensors = {
        "w13_weight": torch.randint(
            256, (NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2), dtype=torch.uint8, generator=generator
        ),
        "w2_weight": torch.randint(
            256, (NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE // 2), dtype=torch.uint8, generator=generator
        ),
        "w13_weight_scale": torch.full(
            (NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // GROUP_SIZE), 127, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
        "w2_weight_scale": torch.full(
            (NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE // GROUP_SIZE), 127, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu),
    }
    layer = SimpleNamespace(
        local_num_experts=NUM_EXPERTS,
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
        group_list=torch.tensor(counts, dtype=torch.int64, device=x.device),
        group_list_type=0,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
        output_dtype=torch.bfloat16,
    )[0]


@torch.inference_mode()
def test_acl_graph_replay_updates_nz_slots(expert_bundle, monkeypatch):
    adapter, store = expert_bundle
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    manager = ExpertOffloadManager()
    manager.device = device
    manager.graph_load_stream = torch.npu.Stream(device=device)
    resident = adapter.load_experts(store, [0, 1], device)
    binding = object.__new__(LayerOffloadBinding)
    binding.__dict__.update(
        manager=manager,
        adapter=adapter,
        host_store=store,
        resident=resident,
        slot_to_expert=(0, 1),
        num_experts=NUM_EXPERTS,
        num_slots=2,
        device=device,
        topk_ids_cpu=torch.empty(2, dtype=torch.int32, device="cpu", pin_memory=True),
        mapping=ExpertMapBuffer(NUM_EXPERTS, device),
    )
    manager.bindings["test"] = binding
    ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
    x = torch.randn(1, HIDDEN_SIZE, generator=torch.Generator().manual_seed(7)).to(device, dtype=torch.bfloat16)
    full = adapter.load_experts(store, range(NUM_EXPERTS), device)
    store.convert_to_native_layout(adapter, device)

    def forbidden_conversion(*args):
        raise AssertionError("graph replay must not format-cast")

    monkeypatch.setattr(adapter.quant_scheme, "process_weights_after_loading", forbidden_conversion)
    pointers = {name: tensor.data_ptr() for name, tensor in resident.items()}
    capture_stream = torch.npu.Stream(device=device)
    with torch.npu.stream(capture_stream):
        manager.capture_stream(None)

    def forward(weights, scale, hidden, counts):
        quantized, token_scale = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=torch.float8_e4m3fn)
        return torch_npu.npu_grouped_matmul(
            x=[quantized],
            weight=[weights],
            scale=None,
            antiquant_scale=[scale],
            per_token_scale=[maybe_normalize_mxfp_scale_layout(token_scale)],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_type=0,
            group_list=counts,
            group_list_type=0,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=torch.bfloat16,
        )[0]

    try:
        # Initialize kernel/workspace paths before capture.
        _gemm(x, resident["w13_weight"], resident["w13_weight_scale"], [1, 1])
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=capture_stream):
            physical = binding.prepare_graph(ids)
            counts = (torch.arange(2, device=device) >= physical.reshape(-1)[0]).to(torch.int64)
            gate, up = forward(resident["w13_weight"], resident["w13_weight_scale"], x, counts).chunk(2, -1)
            hidden = torch.nn.functional.silu(gate) * up
            output = forward(resident["w2_weight"], resident["w2_weight_scale"], hidden, counts)
        for expert_id in (5, 3, 1, 4, 5):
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
    finally:
        manager.unsubscribe_graph_streams()


def _sparse_expert_oracle(store):
    """Pack independent gate, up and down permutations, retaining their logical CPU reference."""

    def projection(weight, scale, columns, signs, *, gate=False, down=False):
        rows = torch.arange(columns.numel())
        groups = torch.arange(scale.size(-1))
        # E2M1 encodes +1 as 2 and -1 as 10, low nibble first.
        codes = torch.where(signs > 0, 2, 10)
        weight.zero_()
        weight[:, rows, columns // 2] = (codes << (4 * (columns % 2))).to(torch.uint8)
        exponents = (rows[:, None] // 3 + groups) % 2 if gate else (rows[:, None] // 5 + groups) % 3 - 1
        expert_exponents = torch.arange(NUM_EXPERTS)[:, None, None] if down else 0
        scale.view(torch.uint8).copy_((127 + exponents + expert_exponents).to(torch.uint8))
        factors = signs * 2.0 ** exponents[rows, columns // GROUP_SIZE]
        return lambda x: x[:, columns] * factors

    w13 = store.tensors["w13_weight"]
    s13 = store.tensors["w13_weight_scale"]
    rows = torch.arange(INTERMEDIATE_SIZE)
    gate = projection(
        w13[:, :INTERMEDIATE_SIZE],
        s13[:, :INTERMEDIATE_SIZE],
        2 * ((5 * rows + 17) % (HIDDEN_SIZE // 2)),
        torch.ones_like(rows),
        gate=True,
    )
    up = projection(
        w13[:, INTERMEDIATE_SIZE:],
        s13[:, INTERMEDIATE_SIZE:],
        2 * ((3 * rows + 25) % (HIDDEN_SIZE // 2)) + 1,
        torch.where(rows % 3 == 1, -1, 1),
    )
    rows = torch.arange(HIDDEN_SIZE)
    down = projection(
        store.tensors["w2_weight"],
        store.tensors["w2_weight_scale"],
        (3 * rows + 11) % INTERMEDIATE_SIZE,
        torch.where(rows % 5 == 1, -1, 1),
        down=True,
    )

    def oracle(x, ids, weights):
        # Input values are exact powers of two. Reproduce the clamped activation
        # and block-of-32 MXFP8 rounding before the sparse down projection.
        x = x.float()
        g, u = gate(x), up(x)
        assert (g > 10).any() and (u > 10).any() and (u < -10).any()
        act = torch.nn.functional.silu(g.clamp_max(10)) * u.clamp(-10, 10)
        blocks = act.bfloat16().float().reshape(x.size(0), -1, GROUP_SIZE)
        _, exp = torch.frexp(blocks.abs().amax(dim=-1, keepdim=True))
        scale = 2.0 ** (exp - 9)
        quant = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
        gains = (2.0**ids * weights).sum(dim=-1, keepdim=True)
        return (down(quant.flatten(1)) * gains).bfloat16()

    return oracle


@pytest.mark.parametrize("max_transfers", [0, 1], ids=["fixed-slots", "replace-slot"])
@torch.inference_mode()
def test_cpu_moe_matches_full_npu(expert_bundle, monkeypatch, max_transfers):
    if not os.environ.get("VLLM_ASCEND_CPU_MOE_TEST_MODEL") and importlib.util.find_spec("cpu_moe_compute") is None:
        pytest.skip("Install the Ascend-enabled cpu-moe-compute wheel for this CPU/NPU test")
    if max_transfers:
        # Make copying one cold expert profitable on every host. The planner and weight DMA stay native.
        from cpu_moe_compute.policy.calibration import CpuMoeCosts

        monkeypatch.setattr(
            "cpu_moe_compute.execution.layer.calibrated_layer_costs",
            lambda *args: CpuMoeCosts(first_route_ns=1000, two_routes_ns=2000, copy_expert_ns=1),
        )
    bootstrap_custom_op_env()
    importlib.import_module("vllm_ascend.vllm_ascend_C")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    config = get_current_vllm_config()
    init_ascend_config(config)
    adapter, store = expert_bundle
    rows, top_k, slots = 3, 2, 2
    moe = FusedMoEConfig(
        num_experts=NUM_EXPERTS,
        experts_per_token=top_k,
        hidden_dim=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_local_experts=NUM_EXPERTS,
        num_logical_experts=NUM_EXPERTS,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=FusedMoEParallelConfig.make(1, 1, 1, 1, config.parallel_config),
        in_dtype=torch.bfloat16,
        swiglu_limit=10.0,
    )
    cpu = CpuMoeConfig(enabled=True, max_num_tokens=rows, balance_max_transfers=max_transfers, cpuinfer_threads=1)
    offload = ExpertOffloadConfig(enabled=True, num_device_experts=slots, cpu_moe=cpu)
    method = ExpertOffloadMoEMethod(AscendFusedMoEMethod(adapter.quant_scheme, moe), moe, offload)
    layer = torch.nn.Module()
    layer.layer_name = "test.experts"
    layer.moe_config, layer.local_num_experts, layer.top_k = moe, NUM_EXPERTS, top_k
    layer.activation, layer.apply_router_weight_on_input = moe.activation, False
    layer.ascend_mc2_mask, layer.ascend_pertoken_scale, layer.global_redundant_expert_num = None, None, 0
    oracle = _sparse_expert_oracle(store)
    for name, tensor in store.tensors.items():
        layer.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
    binding = LayerOffloadBinding(layer, adapter.quant_scheme, offload)
    layer._expert_offload_binding = binding
    method.process_weights_after_loading(layer)
    manager = ExpertOffloadManager()
    manager.initialize(layer)
    context = create_forward_context(None, config, is_padding=torch.tensor([False, False, True], device=device))
    scores = torch.tensor([[0.25, 0.75]] * rows, device=device)
    real_scores = scores.masked_fill(context.is_padding[:, None], 0)
    # Transpose CPU/NPU ownership, repeat a cold expert across tokens, and change the IDs on the padded row.
    cases = (
        [[0, 1], [1, 0], [2, 3]],  # all resident
        [[2, 3], [3, 4], [0, 1]],  # all CPU
        [[2, 0], [1, 2], [5, 4]],  # mixed
        [[1, 5], [4, 0], [2, 1]],  # different mixed assignment
    )
    generator = torch.Generator().manual_seed(73)
    gate_values = torch.tensor([1, 2, 16, -32])
    up_values = torch.tensor([1, 2, 4, 16, -1, -2, -4, -16])
    inputs = []
    for _ in cases:
        sample = torch.empty(rows, HIDDEN_SIZE, dtype=torch.bfloat16)
        shape = (rows, HIDDEN_SIZE // 2)
        sample[:, ::2] = gate_values[torch.randint(len(gate_values), shape, generator=generator)]
        sample[:, 1::2] = up_values[torch.randint(len(up_values), shape, generator=generator)]
        inputs.append(sample)
    hidden = inputs[0].to(device)
    ids = torch.tensor(cases[0], dtype=torch.int32, device=device)
    # Allow two BF16 rounding steps for the partial sums and final combine.
    tolerance = dict(rtol=2 * torch.finfo(torch.bfloat16).eps, atol=0)
    graph = None
    try:
        initialize_cpu_experts(layer, manager, cpu, device)
        with override_forward_context(context):
            manager.has_prefill = True
            expected = []
            for case, sample in zip(cases, inputs):
                hidden.copy_(sample)
                ids.copy_(torch.tensor(case, dtype=ids.dtype, device=device))
                # Prefill uses the full NPU weight pool with the original logical expert IDs.
                reference = method.apply(layer, hidden, real_scores, ids).routed_out.cpu()
                torch.testing.assert_close(
                    reference, oracle(sample, torch.tensor(case), real_scores.cpu()), **tolerance
                )
                expected.append(reference)
            manager.has_prefill = False
            dispatcher = importlib.import_module("cpu_moe_compute.dispatch.poll_submission")._WORKER.engine
            submitted_before = dispatcher.stats()[0]
            for case, sample, reference in zip(cases, inputs, expected):
                hidden.copy_(sample)
                ids.copy_(torch.tensor(case, dtype=ids.dtype, device=device))
                eager = method.apply(layer, hidden, real_scores, ids).routed_out
                torch.testing.assert_close(eager.cpu(), reference, **tolerance)
            assert dispatcher.stats()[0] == submitted_before + len(cases)

            manager.cpu_runtime.validate_graph_capacity(1)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = method.apply(layer, hidden, scores, ids).routed_out
            maps = []
            torch.npu.synchronize()
            for index in (2, 0, 1, 3, 1):
                hidden.copy_(inputs[index])
                ids.copy_(torch.tensor(cases[index], dtype=ids.dtype, device=device))
                submitted_before = dispatcher.stats()[0]
                graph.replay()
                torch.testing.assert_close(output.cpu(), expected[index], **tolerance)
                assert dispatcher.stats()[0] == submitted_before + 1
                maps.append(tuple(binding.mapping.device_map.cpu().tolist()))
            assert (len(set(maps)) > 1) == bool(max_transfers)
    finally:
        # Release the standalone captured graph before retiring its mapped host buffers.
        del graph
        manager.shutdown()


class _ExpertOffloadAudit(TypedDict):
    steps: list[dict[str, bool | int | str]]
    replays: int
    prefetches: int
    prefetch_after_replay: int


class ExpertOffloadAuditWorker:
    # vLLM installs extension methods on its worker instance.
    model_runner: "NPUModelRunner"

    def cpu_moe_compute_trace(self, path):
        from cpu_moe_compute import _kernels
        from cpu_moe_compute.dispatch import poll_submission

        manager = get_manager(self.model_runner.model)
        assert manager is not None and manager.cpu_runtime is not None
        torch.npu.synchronize()
        if path is None:
            _kernels.stop_compute_trace()
        else:
            assert _kernels.start_compute_trace(path)
        return poll_submission._WORKER.engine.prefetch_stats()[0]

    def expert_offload_test_audit(self, action):
        """Inspect a real worker, and observe dispatch without changing its decisions."""
        runner = self.model_runner
        manager = get_manager(runner.model)
        assert manager is not None
        if action == "install":
            assert manager.bindings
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
            "capture_sizes": list(runner.cudagraph_manager.capture_sizes),
            "layer_names": [binding.layer_name for binding in bindings],
            "loaded": all(binding.host_store.prepared for binding in bindings),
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


def test_checkpoint_prefill_graph_decode_capacity_fallback_and_cleanup(tiny_checkpoint):
    """A different model name must pass the same loader/layout contract end to end."""
    prompts = [[2 + (offset + index) % 200 for index in range(40)] for offset in range(3)]
    batches = [[prompts[0]], prompts[:2], prompts, [prompts[1]]]
    common = dict(
        model=tiny_checkpoint,
        skip_tokenizer_init=True,
        worker_extension_cls=f"{__name__}.ExpertOffloadAuditWorker",
        dtype="bfloat16",
        quantization="ascend",
        async_scheduling=False,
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
        assert set(before["capture_sizes"]) == {1, 2}
        assert after["addresses"] == before["addresses"]
        assert len(before["pool_addresses"]) == 2
        assert before["pool_addresses"][0] != before["pool_addresses"][1]
        assert after["pool_addresses"] == before["pool_addresses"]
        assert after["prefetches"] > 0
        assert after["prefetch_after_replay"] > replayed["prefetch_after_replay"]
        assert after["replays"] > 0
        assert any(step["prefill"] for step in after["steps"])
        assert any(not step["prefill"] and step["mode"] == "FULL" for step in after["steps"])
        assert any(not step["prefill"] and step["mode"] == "NONE" and step["tokens"] > 2 for step in after["steps"])
        closed = llm.collective_rpc("expert_offload_test_audit", args=("close",))[0]
        assert closed["released"]
    finally:
        _stop(llm)
    reference = LLM(**common, enforce_eager=True)
    try:
        expected = _generate_batches(reference, batches)
    finally:
        _stop(reference)
    assert len(actual) == len(expected)
    for (actual_tokens, actual_logprobs), (expected_tokens, expected_logprobs) in zip(actual, expected):
        assert actual_tokens == expected_tokens
        torch.testing.assert_close(torch.tensor(actual_logprobs), torch.tensor(expected_logprobs), rtol=1e-3, atol=1e-3)


def test_cpu_moe_deepseek_v4_checkpoint(tmp_path):
    model = os.environ.get("VLLM_ASCEND_CPU_MOE_TEST_MODEL")
    if not model:
        pytest.skip("Set VLLM_ASCEND_CPU_MOE_TEST_MODEL to a local DeepSeek V4 W4A8 MXFP4 checkpoint")
    # An explicitly selected hardware run requires the production wheel.
    importlib.import_module("cpu_moe_compute._dispatch")
    config = json.loads((Path(model) / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "deepseek_v4"
    offload = {"enabled": True, "num_device_experts": config["num_experts_per_tok"]}
    common = dict(
        model=model,
        trust_remote_code=True,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        async_scheduling=False,
        max_num_seqs=1,
        max_model_len=128,
        max_num_batched_tokens=128,
        enable_prefix_caching=False,
        worker_extension_cls=f"{__name__}.ExpertOffloadAuditWorker",
        seed=17,
    )
    batches = [[[17, 23, 41, 59, 31, 37, 53, 11]]]
    reference = LLM(**common, enforce_eager=True, additional_config={"expert_offload_config": offload})
    try:
        [(expected_tokens, expected_logprobs)] = _generate_batches(reference, batches)
    finally:
        _stop(reference)

    for mode in ("eager", "graph"):
        graph = mode == "graph"
        cpu = {"enabled": True, "max_num_tokens": 1, "balance_max_transfers": 0, "prefetch_enabled": graph}
        llm = LLM(
            **common,
            enforce_eager=not graph,
            compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]}
            if graph
            else {"mode": 0, "cudagraph_mode": "NONE"},
            additional_config={"expert_offload_config": {**offload, "cpu_moe": cpu}},
        )
        try:
            if graph:
                llm.collective_rpc("expert_offload_test_audit", args=("install",))
            trace = tmp_path / f"cpu-routes-{mode}.jsonl"
            before = llm.collective_rpc("cpu_moe_compute_trace", args=(str(trace),))[0]
            try:
                [(tokens, logprobs)] = _generate_batches(llm, batches)
            finally:
                after = llm.collective_rpc("cpu_moe_compute_trace", args=(None,))[0]
            if graph:
                assert llm.collective_rpc("expert_offload_test_audit", args=("snapshot",))[0]["replays"] > 0
                assert after > before
        finally:
            _stop(llm)
        # Trace only the request, excluding warmup and capture. All-resident
        # submissions also reach the dispatcher but have zero CPU expert routes.
        events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        assert any(e["event"] == "cpu_moe.compute" and e["expert_route_count"] > 0 for e in events)
        assert tokens == expected_tokens
        torch.testing.assert_close(torch.tensor(logprobs), torch.tensor(expected_logprobs), rtol=0.02, atol=0.05)
