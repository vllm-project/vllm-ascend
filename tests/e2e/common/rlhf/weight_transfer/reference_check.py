# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Startup-load reference and two-update equivalence checks."""

import base64
import hashlib
import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch
from PIL import Image
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.rlhf.common import post_control, rlhf_server, wait_for_free_device_memory
from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase
from tests.e2e.common.rlhf.weight_transfer.weight_source import (
    FIXED_WEIGHT_SEED,
    FixedRandomWeightSource,
    fixed_startup_checkpoint,
)

UPDATE_ROUNDS = 2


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
    # Colocated IPC transfers need the CaMem pool for level-2 sleep. Draft
    # HCCL transfers use separate NPUs and do not need sleep mode.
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


@dataclass
class ServerSignature:
    generation: list
    weights: list | None = None

    def same_generation(self, other):
        return self.generation == other.generation

    def matches(self, other):
        return self.same_generation(other) and self.weights == other.weights


class TokenLogprobsSignature(ServerSignature):
    def same_generation(self, other):
        for (tokens, scores), (expected_tokens, expected_scores) in zip(self.generation, other.generation, strict=True):
            if tokens != expected_tokens or any(
                step != pytest.approx(expected, abs=1e-4, rel=0)
                for step, expected in zip(scores, expected_scores, strict=True)
            ):
                return False
        return True


def observe_deepseek_v4_reload(server, case: WeightUpdateModelCase, tp_size: int) -> ServerSignature:
    result = []
    for prompt in case.prompts:
        choice = post_control(
            server,
            "v1/completions",
            json={
                "model": case.model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": 8,
                "ignore_eos": True,
                "logprobs": 5,
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
            },
        ).json()["choices"][0]
        tokens, scores = choice["token_ids"], choice["logprobs"]["top_logprobs"]
        assert len(tokens) == len(scores) == 8 and all(len(step) >= 5 for step in scores)
        result.append((tokens, scores))
    ranks = post_control(server, "collective_rpc", json={"method": "dsv4_weight_signature"}).json()["results"]
    assert [entry["rank"] for entry in ranks] == list(range(tp_size))
    layer_count = case.hf_overrides["num_hidden_layers"]
    for entry in ranks:
        assert all(len(entry[key]) == layer_count for key in ("wo_a", "sinks", "experts")), entry
    return TokenLogprobsSignature(result, ranks)


def server_signature(server, case, tp_size):
    if case.observe_reload:
        return case.observe_reload(server, case, tp_size)
    return ServerSignature(
        generation_signature(server.get_client(), case.model, prompts=case.prompts, image_prompt=case.image_prompt)
    )


# Reuse a startup reference only for the same model, memory, TP, logical device
# and effective child-server environment. Transport and packing do not affect it.
_REFERENCE_SIGNATURES: dict[tuple[str, int, float, int, int, tuple[tuple[str, str], ...]], ServerSignature] = {}


def reference_signature(
    source: FixedRandomWeightSource,
    case: WeightUpdateModelCase,
    *,
    port: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    device_index: int,
    env_dict: dict[str, str] | None = None,
    payload_seed: int = FIXED_WEIGHT_SEED,
    server_host: str = "127.0.0.1",
) -> ServerSignature:
    """Signature of a server that loaded the payload at normal startup.

    This is the correctness oracle and it never runs the live-update path, so a
    transfer that silently drops, renames, reshapes or recasts part of the
    payload cannot make the comparison pass. Independent server processes also
    keep the baseline free of whatever the live path does to the model (graph
    capture, layerwise reload state, derived representations).
    """
    cache_key = (
        case.id,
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
        signature = server_signature(server, case, tensor_parallel_size)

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
    source: FixedRandomWeightSource,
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
        payload_seed=source.seed,
        port=get_open_port(),
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        device_index=device_index,
        env_dict=env_dict,
    )
    for rank in range(tensor_parallel_size):
        wait_for_free_device_memory(device_index + rank, gpu_memory_utilization)
    port = get_open_port()
    with rlhf_server(
        case.model,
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
    ) as server:
        dummy_signature = server_signature(server, case, tensor_parallel_size)
        yield server, reference, dummy_signature


def assert_weight_update_matches_reference(
    dummy_signature,
    reference_signature,
    updated_signatures,
    case: WeightUpdateModelCase,
    *,
    round_references: tuple[ServerSignature, ...] | None = None,
) -> None:
    """Compare every live update against independent startup loading.

    Dummy output must differ to prove the payload is observable. The first
    update proves that transfer takes effect; repeated reload checks that
    layerwise reload and graph-captured storage preserve the same behavior.
    Comparing updates only to each other could hide consistently wrong loads.
    """
    assert not dummy_signature.same_generation(reference_signature), (
        f"{case.id}: a dummy-loaded model already matches a normally loaded one; "
        "the reference cannot observe the payload"
    )
    assert len(updated_signatures) == UPDATE_ROUNDS, (
        f"{case.id}: expected {UPDATE_ROUNDS} updates, got {len(updated_signatures)}"
    )
    expected = (reference_signature,) * UPDATE_ROUNDS if round_references is None else round_references
    for update_round, (signature, reference) in enumerate(zip(updated_signatures, expected, strict=True), start=1):
        phase = "first live weight update" if update_round == 1 else "repeated live reload"
        assert signature.matches(reference), (
            f"{case.id}: {phase} (round {update_round}) does not match normal startup loading of the same weights"
        )


class WeightUpdateTestWorkerExtension:
    """Read real worker parameters through the development collective RPC."""

    if TYPE_CHECKING:
        # Supplied by the worker class when the extension is composed at runtime.
        get_model: Callable[[], torch.nn.Module]
        get_draft_model: Callable[[], torch.nn.Module | None]
        model_runner: Any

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


def _digest(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


class DeepSeekV4ReloadProbe(WeightUpdateTestWorkerExtension):
    def dsv4_weight_signature(self):
        weights = {}
        sinks = {}
        experts = {}
        for name, param in self.model_runner.model.named_parameters():
            if name.endswith(".self_attn.wo_a.weight"):
                weights[name] = (_digest(param), list(param.shape), list(param.stride()))
            elif name.endswith(".attn_sink"):
                sinks[name] = _digest(param)
            elif name.endswith(".w2_weight"):
                # Probe one routed expert per layer without copying all expert weights to the host.
                experts[name] = _digest(param[0])
        return {"rank": get_tensor_model_parallel_rank(), "wo_a": weights, "sinks": sinks, "experts": experts}

    def start_packed_transfer_capture(self, backend: str):
        self._packed_chunks = 0
        self._packed_slots = 0
        if backend == "npu_ipc":
            from vllm_ascend.distributed.weight_transfer import npu_ipc_engine

            consume = npu_ipc_engine.packed_npu_ipc_consumer

            def record_ipc_chunk(*args, **kwargs):
                weights = consume(*args, **kwargs)
                self._packed_chunks += 1
                return weights

            npu_ipc_engine.packed_npu_ipc_consumer = record_ipc_chunk
        elif backend == "hccl":
            from vllm_ascend.distributed.weight_transfer import hccl_engine

            consume = hccl_engine.packed_broadcast_consumer

            def record_hccl_chunks(**kwargs):
                self._packed_slots = kwargs["num_buffers"]
                load = kwargs["post_unpack_func"]

                def record_chunk(weights):
                    load(weights)
                    self._packed_chunks += 1

                consume(**{**kwargs, "post_unpack_func": record_chunk})

            hccl_engine.packed_broadcast_consumer = record_hccl_chunks
        else:
            raise ValueError(f"Unsupported packed transfer backend: {backend}")

    def packed_transfer_progress(self):
        return {"chunks": self._packed_chunks, "slots": self._packed_slots}

    def dsv4_graph_state(self):
        return {
            **self.snapshot_graph_execution(),
            "pid": os.getpid(),
            "pointers": {
                name: param.data_ptr()
                for name, param in self.model_runner.model.named_parameters()
                if name.endswith(".self_attn.wo_a.weight")
            },
        }


def observe_packed_transfers(server, backend: str, tp_size: int):
    """Check each round reaches the packed consumer on every inference worker."""
    post_control(
        server,
        "collective_rpc",
        json={"method": "start_packed_transfer_capture", "kwargs": {"backend": backend}},
    )
    previous = [0] * tp_size

    def check_round():
        results = post_control(server, "collective_rpc", json={"method": "packed_transfer_progress"}).json()["results"]
        assert len(results) == tp_size, results
        for rank, result in enumerate(results):
            chunks = result["chunks"] - previous[rank]
            # IPC must consume a packed chunk. HCCL must also reuse a buffer slot.
            assert chunks > result["slots"], (backend, rank, chunks, result["slots"])
            previous[rank] = result["chunks"]

    return check_round


def snapshot_weight_update_models(server):
    response = post_control(server, "collective_rpc", json={"method": "snapshot_weight_update_models"})
    results = response.json()["results"]
    assert len(results) == 1
    return results[0]


def parameter_digests(snapshot):
    return {model: {name: value["digest"] for name, value in params.items()} for model, params in snapshot.items()}


def parameter_addresses(snapshot):
    return {model: {name: value["data_ptr"] for name, value in params.items()} for model, params in snapshot.items()}


def draft_serve_args(checkpoint: Path, speculative_case, port: int, *, enforce_eager: bool, live: bool) -> list[str]:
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
            tensor_parallel_size=1,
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
        "--worker-extension-cls",
        "tests.e2e.common.rlhf.weight_transfer.reference_check.WeightUpdateTestWorkerExtension",
    ]
    if enforce_eager:
        args.append("--enforce-eager")
    else:
        args += [
            "--compilation-config",
            '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8]}',
        ]
    if live:
        args += ["--weight-transfer-config", '{"backend": "hccl"}']
    return args
