# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Startup-load reference and live-update equivalence checks."""

import base64
import hashlib
import json
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from PIL import Image
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.rlhf.common import post_control, rlhf_server, wait_for_free_device_memory
from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateAudit, WeightUpdateModelCase
from tests.e2e.common.rlhf.weight_transfer.weight_source import (
    FIXED_WEIGHT_SEED,
    FixedRandomWeightSource,
    fixed_startup_checkpoint,
)

UPDATE_ROUNDS = 2


def capture_update_result(server, case, *, audit: WeightUpdateAudit | None = None):
    generation = generation_signature(
        server.get_client(),
        case.model,
        prompts=case.prompts,
        image_prompt=case.image_prompt,
    )
    if audit is None:
        return generation
    return {"generation": generation, "tensors": audit.capture_tensors(server)}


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
    tuple[str, int, float, int, int, tuple[tuple[str, str], ...]], list[tuple[str, tuple[float, ...]]]
] = {}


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
        dummy_signature = generation_signature(
            server.get_client(), case.model, prompts=case.prompts, image_prompt=case.image_prompt
        )
        yield server, reference, dummy_signature


@contextmanager
def hccl_weight_transfer_servers(
    sources,
    case,
    *,
    backend,
    tensor_parallel_size,
    device_index,
    gpu_memory_utilization,
    env_dict,
    audit: WeightUpdateAudit | None = None,
):
    """Build independent references for explicit HCCL update sources.

    Keep A's temporary directory alive for the live server's config/recipe.
    Both references finish before the live server starts, sharing one NPU.
    No reference cache is used: each source has independent weights/scales.
    """
    references = {}
    with ExitStack() as stack:
        model_directory = None
        for name, source in sources.items():
            directory = stack.enter_context(fixed_startup_checkpoint(source))
            if model_directory is None:
                model_directory = directory
            for rank in range(tensor_parallel_size):
                wait_for_free_device_memory(device_index + rank, gpu_memory_utilization)
            port = get_open_port()
            with rlhf_server(
                directory,
                vllm_serve_args=reference_serve_args(
                    case,
                    port=port,
                    gpu_memory_utilization=gpu_memory_utilization,
                    tensor_parallel_size=tensor_parallel_size,
                ),
                server_host="127.0.0.1",
                server_port=port,
                env_dict=env_dict,
            ) as server:
                references[name] = capture_update_result(server, case, audit=audit)
        for rank in range(tensor_parallel_size):
            wait_for_free_device_memory(device_index + rank, gpu_memory_utilization)
        port = get_open_port()
        with rlhf_server(
            model_directory,
            vllm_serve_args=[
                "--tokenizer",
                case.model,
                "--served-model-name",
                case.model,
                *live_update_serve_args(
                    case,
                    backend=backend,
                    port=port,
                    gpu_memory_utilization=gpu_memory_utilization,
                    tensor_parallel_size=tensor_parallel_size,
                ),
            ],
            server_host="127.0.0.1",
            server_port=port,
            env_dict=env_dict,
        ) as server:
            dummy = None if audit is not None else capture_update_result(server, case)
            yield server, references, dummy


def assert_weight_update_matches_reference(
    dummy_signature, reference_signature, updated_signatures, case: WeightUpdateModelCase, *, second_reference=None
) -> None:
    """Compare every live update against independent startup loading.

    Dummy output must differ to prove the payload is observable. The first
    update proves that transfer takes effect; repeated reload checks that
    layerwise reload and graph-captured storage preserve the same behavior.
    Comparing updates only to each other could hide consistently wrong loads.
    """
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


def _mx_buffer_bytes(tensor: torch.Tensor) -> bytes:
    """Copy one MX inference buffer off the device and return its raw bytes.

    The MXFP4 kernels consume a transposed FRACTAL_NZ view, and CANN cannot copy
    that non-contiguous internal format to the host (nor clone it on-device).
    Undo the view before copying so the source of the copy is contiguous, then
    restore the logical host layout: every round then hashes the same buffer the
    kernel reads, in a layout the device copy actually supports.
    """
    value = tensor.detach()
    untransposed = value.ndim >= 2 and not value.is_contiguous() and value.transpose(-1, -2).is_contiguous()
    if untransposed:
        value = value.transpose(-1, -2)
    if value.dtype == torch.float4_e2m1fn_x2:
        # The semantic FP4 dtype has no host copy; hash its packed bytes instead.
        value = value.view(torch.uint8)
    value = value.cpu()
    if untransposed:
        value = value.transpose(-1, -2)
    return value.contiguous().view(torch.uint8).numpy().tobytes()


class _MXAuditWorker:
    """Inspect representative MX dense/MoE layers without changing reload behavior."""

    original_shapes_attribute: str

    @property
    def weight_dtypes(self) -> tuple[torch.dtype, ...]:
        """Dtypes the served weight may hold, resolved on use.

        A subclass names the FP4 dtype only when the audit runs, so importing
        this module needs neither torch_npu nor a torch build that carries it.
        """
        raise NotImplementedError

    def _mx_tensors(self):
        """Yield the same inference buffers for content and address checks."""
        kinds = set()
        for prefix, layer in self.model_runner.model.named_modules():
            original_shapes = getattr(layer, self.original_shapes_attribute, None)
            if original_shapes is None:
                continue
            kind = "moe" if "w13_weight" in original_shapes else "linear"
            if kind in kinds:
                continue
            assert getattr(layer, "_already_called_process_weights_after_loading", False), (
                f"{prefix}: MX post-processing was skipped"
            )
            kinds.add(kind)
            for name in ("w13_weight", "w2_weight") if kind == "moe" else ("weight",):
                for tensor_name in (name, name + "_scale"):
                    tensor = getattr(layer, tensor_name, None)
                    if tensor is None:
                        values = getattr(layer, tensor_name + "_list", None)
                        if values is None:
                            values = getattr(layer, "cann_mega_moe_" + tensor_name + "_list")
                        tensor = values[0]
                    elif kind == "moe":
                        tensor = tensor[0]
                    expected_dtypes = self.weight_dtypes if tensor_name == name else (torch.uint8, torch.float8_e8m0fnu)
                    assert tensor.dtype in expected_dtypes, (prefix, tensor_name, tensor.dtype)
                    assert tensor.element_size() == 1, (
                        prefix,
                        tensor_name,
                        tensor.dtype,
                    )
                    yield prefix + "." + tensor_name, tensor
        assert kinds == {"linear", "moe"}, f"Missing MX layer types: {kinds}"

    def mx_snapshot(self):
        tensors = {}
        for name, tensor in self._mx_tensors():
            raw = _mx_buffer_bytes(tensor)
            tensors[name] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        return tensors

    def mx_pointers(self):
        return {name: tensor.data_ptr() for name, tensor in self._mx_tensors()}


class MXFP8AuditWorker(_MXAuditWorker):
    """W8A8-MXFP8 layers keep FP8 weights and uint8 E8M0 scales."""

    original_shapes_attribute = "_mxfp8_original_shapes"

    @property
    def weight_dtypes(self) -> tuple[torch.dtype, ...]:
        return (torch.float8_e4m3fn,)


class MXFP4AuditWorker(_MXAuditWorker):
    """W4A8-MXFP4 layers keep packed uint8 or semantic FP4 weights and uint8 scales."""

    original_shapes_attribute = "_mxfp4_original_shapes"

    @property
    def weight_dtypes(self) -> tuple[torch.dtype, ...]:
        return (torch.uint8, torch.float4_e2m1fn_x2)


def capture_quantized_pointers(server):
    """Capture live receiver addresses without running dummy-weight inference."""
    return post_control(server, "collective_rpc", json={"method": "mx_pointers"}).json()["results"]


def assert_quantized_storage_unchanged(initial, updates, case):
    """Compare dummy -> A -> B -> A addresses within the same receiver only."""
    assert initial and all(initial), f"{case.id}: missing initial inference tensor addresses"
    assert len(updates) == 3, f"{case.id}: expected three A/B/A address snapshots"
    for update_round, actual in enumerate(updates, start=1):
        assert len(actual) == len(initial), f"{case.id}: worker count changed in round {update_round}"
        for rank, (before, after) in enumerate(zip(initial, actual, strict=True)):
            assert before.keys() == after.keys(), f"{case.id}: rank {rank} inference tensor names changed"
            for name, pointer in before.items():
                assert after[name] == pointer, (
                    f"{case.id}: rank {rank} {name} moved after update {update_round}: {pointer} -> {after[name]}"
                )


def assert_quantized_updates(references, updates, case):
    assert len(references) == 2 and len(updates) == 3, f"{case.id}: expected A/B/A and two fresh-load baselines"
    for index, actual in enumerate(updates):
        assert actual == references[index % 2], f"{case.id}: round {index + 1} differs from fresh-load"
    assert updates[0]["generation"] != updates[1]["generation"], "A/B inference results did not change"
    for rank_a, rank_b in zip(updates[0]["tensors"], updates[1]["tensors"], strict=True):
        assert rank_a.keys() == rank_b.keys()
        for name in rank_a:
            assert rank_a[name]["sha256"] != rank_b[name]["sha256"], f"{name}: A/B value unchanged"


class MXWeightUpdateAudit:
    """Keep MX RPCs and assertions outside the transport runner."""

    @staticmethod
    def capture_tensors(server):
        return post_control(server, "collective_rpc", json={"method": "mx_snapshot"}).json()["results"]

    @staticmethod
    def capture_state(server):
        return capture_quantized_pointers(server)

    @staticmethod
    def check_updates(*, initial_state, updated_states, references, updates, case):
        assert_quantized_storage_unchanged(initial_state, updated_states, case)
        assert_quantized_updates(references, updates, case)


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
        for role, owner in (("target", self.model_runner), ("draft", self.model_runner.speculator)):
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
        "--worker-extension-cls",
        "tests.e2e.common.rlhf.weight_transfer.reference_check.WeightUpdateTestWorkerExtension",
        "--compilation-config",
        '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8]}',
    ]
    if live:
        args += ["--weight-transfer-config", json.dumps({"backend": backend})]
    return args
