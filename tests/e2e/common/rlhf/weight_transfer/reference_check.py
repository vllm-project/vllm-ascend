# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Startup-load reference and live-update equivalence checks."""

import base64
import hashlib
import json
from collections.abc import Callable
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from PIL import Image
from vllm.distributed.weight_transfer.base import WeightSource
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.rlhf.common import post_control, rlhf_server, wait_for_free_device_memory
from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase
from tests.e2e.common.rlhf.weight_transfer.weight_source import (
    FIXED_WEIGHT_SEED,
    dummy_startup_config,
    fixed_startup_checkpoint,
)

UPDATE_ROUNDS = 2
WORKER_EXTENSION_ARGS = (
    "--worker-extension-cls",
    "tests.e2e.common.rlhf.weight_transfer.reference_check.WeightUpdateTestWorkerExtension",
)


FULL_DECODE_ONLY_CONFIG = '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]}'


def _common_serve_args(
    case: WeightUpdateModelCase,
    *,
    port: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    max_model_len: int = 1024,
    enable_sleep_mode: bool = True,
    compilation_config: str | None = FULL_DECODE_ONLY_CONFIG,
    additional_config: str = '{"weight_nz_mode": 0}',
) -> list[str]:
    """Flags a live-update lane and its reference share.

    Holding them in one place is what makes the two signatures comparable: the
    reference may differ from the lane in exactly one way — it loads the payload
    at startup instead of starting from dummy weights and receiving it live.
    dtype, graph mode, NZ layout, memory budget, max length, tokenizer/executor
    backend and config overrides all stay identical.
    """
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--port",
        str(port),
        "--trust-remote-code",
        "--additional-config",
        additional_config,
        *case.server_args(),
    ]
    if compilation_config is not None:
        args += ["--compilation-config", compilation_config]
    # Full-target IPC transfers use the CaMem pool for level-2 sleep. Draft
    # transactions retain the other model's weights without sleeping.
    if enable_sleep_mode:
        args.append("--enable-sleep-mode")
    return args


def live_update_serve_args(
    case: WeightUpdateModelCase,
    *,
    backend: str,
    port: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int = 1,
) -> list[str]:
    """A lane that starts from dummy weights and receives W over ``backend``."""
    return [
        "--tokenizer",
        case.model,
        "--served-model-name",
        case.model,
        "--load-format",
        "dummy",
        "--weight-transfer-config",
        json.dumps({"backend": backend}),
        *_common_serve_args(
            case,
            port=port,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
        ),
    ]


def reference_serve_args(
    case: WeightUpdateModelCase,
    *,
    port: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int = 1,
) -> list[str]:
    """A server that loads the transfer's payload at normal startup.

    No ``--load-format dummy`` and no transfer backend: this server must be
    correct on its own. It serves under the case's model name and tokenizer so
    both servers answer to the same ``model`` argument in the client calls.
    """
    return [
        "--tokenizer",
        case.model,
        "--served-model-name",
        case.model,
        *_common_serve_args(
            case,
            port=port,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
        ),
    ]


# Reuse a startup reference only for the same model, memory, TP, logical device
# and effective child-server environment. Transport and packing do not affect it.
_REFERENCE_SIGNATURES: dict[
    tuple[str, tuple[str, ...], int, float, int, int, tuple[tuple[str, str], ...]], list[tuple[str, tuple[float, ...]]]
] = {}


def reference_signature(
    source: WeightSource,
    case: WeightUpdateModelCase,
    *,
    port: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    device_index: int,
    env_dict: dict[str, str] | None = None,
    payload_seed: int = FIXED_WEIGHT_SEED,
    server_host: str = "127.0.0.1",
) -> list[tuple[str, tuple[float, ...]]]:
    """Signature of a server that loaded the payload at normal startup.

    This is the correctness oracle and it never runs the live-update path, so a
    transfer that silently drops, renames, reshapes or recasts part of the
    payload cannot make the comparison pass. Independent server processes also
    keep the baseline free of whatever the live path does to the model (graph
    capture, layerwise reload state, derived representations).
    """
    cache_key = (
        case.id,
        case.quantized_modules,
        payload_seed,
        gpu_memory_utilization,
        tensor_parallel_size,
        device_index,
        tuple(sorted((env_dict or {}).items())),
    )
    cached = _REFERENCE_SIGNATURES.get(cache_key)
    if cached is not None:
        return cached

    for rank in range(tensor_parallel_size):
        wait_for_free_device_memory(device_index + rank, gpu_memory_utilization)
    with (
        fixed_startup_checkpoint(source) as checkpoint_dir,
        rlhf_server(
            checkpoint_dir,
            vllm_serve_args=reference_serve_args(
                case,
                port=port,
                gpu_memory_utilization=gpu_memory_utilization,
                tensor_parallel_size=tensor_parallel_size,
            ),
            server_host=server_host,
            server_port=port,
            env_dict=env_dict,
        ) as server,
    ):
        signature = generation_signature(
            server.get_client(), case.model, prompts=case.prompts, image_prompt=case.image_prompt
        )

    _REFERENCE_SIGNATURES[cache_key] = signature
    return signature


IMAGE_PROMPT = "Describe the colors of this image in one short sentence."


def _quadrant_png_data_url(size: int = 384) -> str:
    """``size`` is the model's ``vision_min_pixels`` side (384 x 384), so the
    processor does not have to resize the input
    """
    half = size // 2
    image = Image.new("RGB", (size, size), (0, 0, 128))
    image.paste((255, 0, 128), (half, 0, size, half))
    image.paste((0, 255, 128), (0, half, half, size))
    image.paste((255, 255, 128), (half, half, size, size))

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


IMAGE_DATA_URL = _quadrant_png_data_url()


def generation_signature(
    client, model: str, *, prompts: tuple[str | tuple[int, ...], ...], image_prompt: bool = False
) -> list[tuple[str, tuple[float, ...]]]:
    """Capture deterministic text and logprobs for exact reload comparison.

    ``image_prompt`` appends one chat request carrying an image for multimodal
    cases: the vision tower only runs when an image is in the batch, so without
    it a dropped, renamed or reshaped vision tensor would not move the signature
    and the case would prove nothing about the tower.
    """
    signature = []
    for prompt in prompts:
        response = client.completions.create(
            model=model,
            prompt=list(prompt) if isinstance(prompt, tuple) else prompt,
            max_tokens=8,
            temperature=0,
            logprobs=1,
            seed=0,
        )
        choice = response.choices[0]
        token_logprobs = tuple(choice.logprobs.token_logprobs or ())
        assert token_logprobs, f"{model}: generation returned no token logprobs"
        signature.append((choice.text, token_logprobs))
    if image_prompt:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": IMAGE_PROMPT},
                        {"type": "image_url", "image_url": {"url": IMAGE_DATA_URL}},
                    ],
                }
            ],
            max_tokens=8,
            temperature=0,
            seed=0,
            logprobs=True,
        )
        choice = response.choices[0]
        token_logprobs = tuple(item.logprob for item in (choice.logprobs.content or ()))
        assert token_logprobs, f"{model}: image generation returned no token logprobs"
        signature.append((choice.message.content or "", token_logprobs))
    return signature


@contextmanager
def weight_transfer_servers(
    source: WeightSource,
    case: WeightUpdateModelCase,
    *,
    backend: str,
    tensor_parallel_size: int,
    device_index: int,
    gpu_memory_utilization: float,
    env_dict: dict[str, str],
):
    """Load W independently, then start the dummy lane under identical settings.

    The reference server must release every TP device before the live-update
    server starts. Both use the case's environment and the same generated W.
    """
    reference = reference_signature(
        source,
        case,
        payload_seed=getattr(source, "seed", FIXED_WEIGHT_SEED),
        port=get_open_port(),
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        device_index=device_index,
        env_dict=env_dict,
    )
    for rank in range(tensor_parallel_size):
        wait_for_free_device_memory(device_index + rank, gpu_memory_utilization)
    port = get_open_port()
    with (
        dummy_startup_config(source) as config_dir,
        rlhf_server(
            config_dir or case.model,
            vllm_serve_args=live_update_serve_args(
                case,
                backend=backend,
                port=port,
                gpu_memory_utilization=gpu_memory_utilization,
                tensor_parallel_size=tensor_parallel_size,
            ),
            server_host="127.0.0.1",
            server_port=port,
            env_dict=env_dict,
        ) as server,
    ):
        # Dummy quantized scales are uninitialized; compare outputs after weights arrive.
        dummy = None
        if config_dir is None:
            dummy = generation_signature(
                server.get_client(), case.model, prompts=case.prompts, image_prompt=case.image_prompt
            )
        yield server, reference, dummy


def assert_weight_update_matches_reference(
    dummy_signature, reference_signature, updated_signatures, case: WeightUpdateModelCase, *, second_reference=None
) -> None:
    """Compare every live update against independent startup loading.

    When available, dummy output must differ from the reference. The first
    update proves that transfer takes effect; repeated reload checks that
    layerwise reload and graph-captured storage preserve the same behavior.
    Comparing updates only to each other could hide consistently wrong loads.
    """
    # Quantized dummy weights have no valid scales until the first transfer.
    if dummy_signature is not None:
        assert dummy_signature != reference_signature, (
            f"{case.id}: a dummy-loaded model already matches a normally loaded one; "
            "the reference cannot observe the payload"
        )
    assert len(updated_signatures) == UPDATE_ROUNDS, (
        f"{case.id}: expected {UPDATE_ROUNDS} updates, got {len(updated_signatures)}"
    )
    if second_reference is None:
        second_reference = reference_signature
    else:
        assert second_reference != reference_signature, f"{case.id}: the two payloads must produce distinct outputs"

    first, second = updated_signatures
    assert first == reference_signature, f"{case.id}: first update differs from its cold start"
    assert second == second_reference, f"{case.id}: second update differs from its cold start"


def _worker_results(server, method: str, tensor_parallel_size: int) -> list[Any]:
    results = post_control(server, "collective_rpc", json={"method": method}).json()["results"]
    assert len(results) == tensor_parallel_size, f"{method}: expected {tensor_parallel_size} worker results"
    return results


def assert_graph_execution_reused(
    before, after, *, tensor_parallel_size: int = 1, roles: tuple[str, ...] = ("target", "draft")
) -> None:
    assert len(before) == len(after) == tensor_parallel_size, "Missing worker graph execution records"
    for rank, (previous, current) in enumerate(zip(before, after)):
        assert current["graphs"] == previous["graphs"], f"Worker {rank}: captured graphs or managers changed"
        assert current["captures"] == previous["captures"], f"Worker {rank}: unexpected graph recapture"
        for role in roles:
            previous_replays = sum(n for name, n in previous["replays"].items() if name.startswith(f"{role}."))
            current_replays = sum(n for name, n in current["replays"].items() if name.startswith(f"{role}."))
            assert current_replays > previous_replays, f"Worker {rank}: {role} executed no full graph replay"


class WeightUpdateTestWorkerExtension:
    """Read real worker parameters through the development collective RPC."""

    if TYPE_CHECKING:
        # Supplied by the worker class when the extension is composed at runtime.
        get_model: Callable[[], torch.nn.Module]
        get_draft_model: Callable[[], torch.nn.Module | None]
        model_runner: Any
        weight_transfer_engine: Any

    def check_weight_update_load_plan(self):
        # Matching cold loading alone would also pass if HCCL ignored the opt-in.
        plan = self.weight_transfer_engine._plan
        assert plan is not None and any(plan.get_dest(name) for name in plan.entries), "No planned writes"
        assert getattr(self, "_first_load_plan", plan) is plan, "HCCL rebuilt the load plan"
        self._first_load_plan = plan

    def draft_model_architecture(self):
        return type(self.get_draft_model()).__name__

    def _weight_update_graph_managers(self):
        managers = {}
        seen = set()
        speculator = getattr(self.model_runner, "speculator", None)
        for role, owner in (("target", self.model_runner), ("draft", speculator)):
            if owner is None:
                continue
            for name, manager in vars(owner).items():
                if name.endswith("cudagraph_manager") and manager is not None and id(manager) not in seen:
                    managers[f"{role}.{name}"] = manager
                    seen.add(id(manager))
        return managers

    def start_graph_execution_capture(self):
        self._graph_methods: list[tuple[Any, Callable, Callable]] = []
        self._graph_replays: dict[str, int] = {}
        self._graph_captures: dict[str, int] = {}
        for name, manager in self._weight_update_graph_managers().items():
            run, capture = manager.run_fullgraph, manager.capture
            self._graph_methods.append((manager, run, capture))
            self._graph_replays[name] = self._graph_captures[name] = 0

            def record_replay(desc, *args, _run=run, _name=name, **kwargs):
                # run_fullgraph replays the captured graph for desc. Count
                # only after it succeeds, rather than counting dispatch attempts.
                result = _run(desc, *args, **kwargs)
                self._graph_replays[_name] += 1
                return result

            def record_capture(*args, _capture=capture, _name=name, **kwargs):
                self._graph_captures[_name] += 1
                return _capture(*args, **kwargs)

            manager.run_fullgraph, manager.capture = record_replay, record_capture
        return self.snapshot_graph_execution()

    def snapshot_graph_execution(self):
        # Discover current managers again so replacing a manager during reload
        # cannot hide a recapture behind hooks attached to the previous one.
        return {
            "graphs": {
                name: {
                    "manager_id": id(manager),
                    "graph_ids": {str(desc): id(graph) for desc, graph in manager.graphs.items()},
                }
                for name, manager in self._weight_update_graph_managers().items()
            },
            "replays": dict(self._graph_replays),
            "captures": dict(self._graph_captures),
        }

    def finish_graph_execution_capture(self):
        for manager, run, capture in self._graph_methods:
            manager.run_fullgraph, manager.capture = run, capture
        self._graph_methods.clear()

    def snapshot_mxfp8_projection(self):
        """Watch one live MXFP8 linear without copying or hashing the model."""
        for name, layer in self.get_model().named_modules():
            if hasattr(layer, "_mxfp8_weight_buf"):
                return {"name": name, "weight": layer.weight.data_ptr(), "scale": layer.weight_scale.data_ptr()}
        raise AssertionError("No MXFP8 target projection found")

    def snapshot_deepseek_v41_mxfp8_projections(self):
        """Track every DeepSeek-V4.1 MXFP8 projection by its checkpoint-facing name."""
        suffixes = (
            ".self_attn.wq_b",
            ".self_attn.indexer.wq_b",
            ".mlp.shared_experts.gate_up_proj",
            ".mlp.shared_experts.down_proj",
        )
        projections = {}
        for name, layer in self.get_model().named_modules():
            weight = getattr(layer, "weight", None)
            scale = getattr(layer, "weight_scale", None)
            if not name.endswith(suffixes) or weight is None or scale is None:
                continue
            if weight.dtype != torch.float8_e4m3fn:
                continue
            projections[name] = {
                "weight": weight.data_ptr(),
                "scale": scale.data_ptr(),
                "weight_shape": tuple(weight.shape),
                "scale_shape": tuple(scale.shape),
            }
        # Six wq_b, one source-layer indexer.wq_b and two shared-expert projections
        # for each of the six layers in the reduced fixture.
        assert len(projections) == 19, (
            f"Expected 19 DeepSeek-V4.1 MXFP8 projections, got {len(projections)}: {sorted(projections)}"
        )
        return projections

    def start_draft_output_capture(self):
        speculator = self.model_runner.speculator
        self._draft_propose = speculator.propose
        self._draft_output: list[list[int]] | None = None

        def capture(input_batch, *args, **kwargs):
            tokens = self._draft_propose(input_batch, *args, **kwargs)
            # Observe the first proposal for a fixed prompt before target
            # verification. Copy it before the runner reuses its output buffer.
            if self._draft_output is None and input_batch.num_reqs:
                self._draft_output = tokens[: input_batch.num_reqs].detach().cpu().tolist()
            return tokens

        speculator.propose = capture

    def finish_draft_output_capture(self):
        self.model_runner.speculator.propose = self._draft_propose
        return self._draft_output

    def snapshot_draft_context_projections(self):
        draft_model = self.get_draft_model()
        assert draft_model is not None, "Draft model is missing"
        # In these BF16 cases, EAGLE3/MTP need no separate weight-derived
        # snapshot; DSpark's merged context WKV is also a registered Parameter.
        # The full parameter snapshot covers their contents and storage.
        # DFlash keeps fused/stacked weights and a norm alias as plain Tensors,
        # outside named_parameters(), so check them separately after reload.
        if not type(draft_model).__name__.endswith("DFlashQwen3ForCausalLM"):
            return {}
        model = draft_model.model
        result = {}
        for name in ("_fused_kv_weight", "_k_norm_weights", "_hidden_norm_weight"):
            value = getattr(model, name, None)
            assert isinstance(value, torch.Tensor), f"Missing required DFlash derived tensor: {name}"
            result[name] = {
                "digest": hashlib.sha256(
                    value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
                "data_ptr": value.data_ptr(),
            }
        return result

    def snapshot_weight_update_models(self):
        result = {}
        for name, model in (("target", self.get_model()), ("draft", self.get_draft_model())):
            assert model is not None, f"{name} model is missing"
            result[name] = {
                key: {
                    "digest": hashlib.sha256(
                        value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                    ).hexdigest(),
                    "data_ptr": value.data_ptr(),
                }
                for key, value in model.named_parameters()
            }
            if name == "draft" and type(model).__name__.endswith("DSparkDeepseekV4ForCausalLM"):
                assert "model.context_wkv_proj.weight" in result[name], (
                    "DSpark merged context WKV must be covered by the parameter snapshot"
                )
            if name == "draft":
                # These BF16 cases omit draft embeddings/heads and share the
                # target copies. Check the relationship on every snapshot;
                # existing digest/address comparisons cover reload correctness.
                target = self.get_model()
                if hasattr(target, "get_language_model"):
                    target = target.get_language_model()
                shared_weights = [("embedding", model.model.embed_tokens.weight, target.model.embed_tokens.weight)]
                if type(model).__name__.endswith("DeepSeekV4MTP"):
                    # MTP computes logits through each layer's shared head.
                    shared_weights.extend(
                        (f"mtp.{layer_id}.lm_head", layer.shared_head.head.weight, target.lm_head.weight)
                        for layer_id, layer in model.model.layers.items()
                    )
                else:
                    shared_weights.append(("lm_head", model.lm_head.weight, target.lm_head.weight))
                for label, draft_weight, target_weight in shared_weights:
                    assert draft_weight.data_ptr() == target_weight.data_ptr(), (
                        f"Draft {label} no longer shares storage with the target"
                    )
        return result


def snapshot_weight_update_models(server):
    response = post_control(server, "collective_rpc", json={"method": "snapshot_weight_update_models"})
    results = response.json()["results"]
    assert len(results) == 1
    return results[0]


def parameter_digests(snapshot):
    return {model: {name: value["digest"] for name, value in params.items()} for model, params in snapshot.items()}


def parameter_addresses(snapshot):
    return {model: {name: value["data_ptr"] for name, value in params.items()} for model, params in snapshot.items()}


def draft_serve_args(
    checkpoint: Path,
    speculative_case,
    port: int,
    *,
    live: bool,
    backend: str = "hccl",
    tensor_parallel_size: int = 1,
) -> list[str]:
    case = speculative_case.target
    args = [
        "--tokenizer",
        case.model,
        "--served-model-name",
        case.id,
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        "128",
        "--no-enable-prefix-caching",
        "--kv-cache-memory-bytes",
        str(128 * 2**20),
        *_common_serve_args(
            case,
            port=port,
            gpu_memory_utilization=0.2,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=128,
            enable_sleep_mode=False,
            compilation_config=None,
            additional_config='{"rl_config": {"enabled": true}}',
        ),
        "--speculative-config",
        json.dumps(
            {
                "method": speculative_case.method,
                "model": str(checkpoint / "draft"),
                "num_speculative_tokens": speculative_case.num_speculative_tokens,
                "draft_sample_method": speculative_case.draft_sample_method,
            }
        ),
        *WORKER_EXTENSION_ARGS,
        "--compilation-config",
        '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8]}',
    ]
    if live:
        args += ["--weight-transfer-config", json.dumps({"backend": backend})]
    return args
