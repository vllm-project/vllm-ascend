# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any, TypedDict
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from vllm import SamplingParams
from vllm.config.compilation import CompilationMode
from vllm.lora.request import LoRARequest

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type

enable_custom_op()

MODEL_PATH = "Qwen/Qwen3-0.6B"
_SINGLE_LORA_MODEL_PATH = os.environ.get("QWEN3_06B_MODEL", MODEL_PATH)
# Qwen/Qwen3-0.6B dense config: hidden=1024, 28 layers, 16 Q heads, 8 KV heads, head_dim=128.
_SINGLE_LORA_HIDDEN_SIZE = 1024
_SINGLE_LORA_Q_OUT_SIZE = 2048
_SINGLE_LORA_KV_OUT_SIZE = 1024
_SINGLE_LORA_NUM_LAYERS = 28
_SINGLE_LORA_ALPHA = 32
_SINGLE_LORA_MAX_TOKENS = 16
_SINGLE_LORA_PROMPTS = [
    "The capital of France is",
    "In computer science, a hash table is",
]
# Logprobs are requested only for the alternating-batch greedy comparisons so
# a flip can be diagnosed as a BF16 top-2 near-tie instead of a regression.
_NEAR_TIE_TOP_K = 5
# Initial top-1/top-2 logprob gap tolerance in nats. The gap equals the logit
# margin because log_softmax cancels in the subtraction. 0.1 nats is an ~10.5%
# top-2 probability ratio and sits inside the compiled-vs-eager decode
# logprob tolerance used in tests/e2e/pull_request/utils.py (0.1378 nats),
# consistent with BF16 roundoff (~0.39% relative). Calibrate from the margins
# emitted by repeated NPU CI runs before tightening.
_NEAR_TIE_LOGPROB_MARGIN = 0.1
LORA_NAME_PATH_MAP = {
    "Alice": "charent/self_cognition_Alice",
    "Bob": "charent/self_cognition_Bob",
    "Cat": "charent/self_cognition_Bob",  # same as Bob
}

LORA_RANK = 8

LORA_TEST_PROMPTS = ["What is GitHub?", "Hi, tell me about you"]
LORA_TEST_EXPECTED = [
    "GitHub is an open-source platform that provides a way to manage and develop software projects. It allows developers to store and manage code, collaborate on projects, and automate tasks.",  # noqa: E501
    "I am Alice, an AI assistant developed by GitHub/Charent.",  # noqa: E501
]


class _ReplayRecord(TypedDict):
    mode: str
    num_tokens: int
    num_active_loras: int


class _SingleLoraAuditState(TypedDict):
    replays: list[_ReplayRecord]
    triton_calls: int
    triton_hits: int
    matmul_calls: int
    compilation_mode: str
    triton_workspace_ranks: list[int]
    captured_lora_cases: list[int]
    captured_sizes: list[int]
    orig_run_fullgraph: Any
    orig_try_triton: Any
    orig_matmul: Any
    wrapper: Any


class SingleLoraV2AuditWorker:
    """Worker extension that observes V2 LoRA graph capture and dispatch."""

    model_runner: Any

    def single_lora_v2_audit(self, action: str) -> dict[str, Any]:
        from vllm_ascend.lora import lora_ops

        runner = self.model_runner
        cg_manager = runner.cudagraph_manager
        assert cg_manager is not None, "Expected FULL_DECODE_ONLY ACLGraph manager to be initialized"

        if action == "install":
            wrappers = [w for w in lora_ops._LORA_WRAPPERS.values() if getattr(w, "_single_lora_slot", False)]
            assert len(wrappers) == 1, f"Expected one single-slot PunicaWrapperNPU, found {len(wrappers)}"
            wrapper = wrappers[0]

            orig_run_fullgraph = cg_manager.run_fullgraph
            orig_try_triton = lora_ops._try_lora_linear_triton
            orig_matmul = wrapper._lora_linear_matmul

            audit: _SingleLoraAuditState = {
                "replays": [],
                "triton_calls": 0,
                "triton_hits": 0,
                "matmul_calls": 0,
                "compilation_mode": str(runner.vllm_config.compilation_config.mode),
                "triton_workspace_ranks": sorted(int(r) for r in wrapper._lora_triton_workspaces),
                "captured_lora_cases": sorted({int(desc.num_active_loras) for desc in cg_manager.graphs}),
                "captured_sizes": sorted({int(desc.num_tokens) for desc in cg_manager.graphs}),
                "orig_run_fullgraph": orig_run_fullgraph,
                "orig_try_triton": orig_try_triton,
                "orig_matmul": orig_matmul,
                "wrapper": wrapper,
            }

            def observed_run_fullgraph(desc, *args, **kwargs):
                audit["replays"].append(
                    {
                        "mode": desc.cg_mode.name,
                        "num_tokens": int(desc.num_tokens),
                        "num_active_loras": int(desc.num_active_loras),
                    }
                )
                return orig_run_fullgraph(desc, *args, **kwargs)

            def observed_try_triton(*args, **kwargs):
                audit["triton_calls"] += 1
                hit = orig_try_triton(*args, **kwargs)
                if hit:
                    audit["triton_hits"] += 1
                return hit

            def observed_matmul(*args, **kwargs):
                audit["matmul_calls"] += 1
                return orig_matmul(*args, **kwargs)

            cg_manager.run_fullgraph = observed_run_fullgraph
            lora_ops._try_lora_linear_triton = observed_try_triton
            wrapper._lora_linear_matmul = observed_matmul
            runner._single_lora_v2_audit = audit

        audit_state: _SingleLoraAuditState = runner._single_lora_v2_audit
        if action == "reset":
            audit_state["replays"] = []
            audit_state["triton_calls"] = 0
            audit_state["triton_hits"] = 0
            audit_state["matmul_calls"] = 0
            return {}

        snapshot: dict[str, Any] = {
            "replays": list(audit_state["replays"]),
            "triton_calls": audit_state["triton_calls"],
            "triton_hits": audit_state["triton_hits"],
            "matmul_calls": audit_state["matmul_calls"],
            "compilation_mode": audit_state["compilation_mode"],
            "triton_workspace_ranks": list(audit_state["triton_workspace_ranks"]),
            "captured_lora_cases": list(audit_state["captured_lora_cases"]),
            "captured_sizes": list(audit_state["captured_sizes"]),
        }
        if action == "uninstall":
            cg_manager.run_fullgraph = audit_state["orig_run_fullgraph"]
            lora_ops._try_lora_linear_triton = audit_state["orig_try_triton"]
            audit_state["wrapper"]._lora_linear_matmul = audit_state["orig_matmul"]
            del runner._single_lora_v2_audit
        return snapshot


def _write_qwen3_qkv_lora(root: Path) -> str:
    """Synthesize a deterministic rank-8 BF16 QKV PEFT adapter for Qwen3-0.6B."""
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": LORA_RANK,
        "lora_alpha": _SINGLE_LORA_ALPHA,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["q_proj", "k_proj", "v_proj"],
        "base_model_name_or_path": MODEL_PATH,
        "inference_mode": True,
    }
    (root / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    proj_out_dims = {
        "q_proj": _SINGLE_LORA_Q_OUT_SIZE,
        "k_proj": _SINGLE_LORA_KV_OUT_SIZE,
        "v_proj": _SINGLE_LORA_KV_OUT_SIZE,
    }
    generator = torch.Generator().manual_seed(7)
    tensors: dict[str, torch.Tensor] = {}
    for layer_idx in range(_SINGLE_LORA_NUM_LAYERS):
        for proj_name, out_dim in proj_out_dims.items():
            prefix = f"base_model.model.model.layers.{layer_idx}.self_attn.{proj_name}"
            lora_a = torch.randn(LORA_RANK, _SINGLE_LORA_HIDDEN_SIZE, generator=generator) * 0.05
            lora_b = torch.randn(out_dim, LORA_RANK, generator=generator) * 0.05
            tensors[f"{prefix}.lora_A.weight"] = lora_a.to(torch.bfloat16)
            tensors[f"{prefix}.lora_B.weight"] = lora_b.to(torch.bfloat16)
    save_file(tensors, str(root / "adapter_model.safetensors"))
    return str(root)


def _generate_tokens_and_logprobs(
    llm: Any,
    prompts: list[str],
    sampling_params: SamplingParams,
    lora_request: LoRARequest | None,
) -> tuple[list[list[int]], list[list[dict[int, float]]]]:
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request, use_tqdm=False)
    token_ids: list[list[int]] = []
    logprobs: list[list[dict[int, float]]] = []
    for output in outputs:
        completion = output.outputs[0]
        token_ids.append(list(completion.token_ids))
        completion_logprobs = completion.logprobs
        assert completion_logprobs is not None, "SamplingParams.logprobs must be enabled for diagnostics"
        logprobs.append(
            [{token_id: float(logprob.logprob) for token_id, logprob in step.items()} for step in completion_logprobs]
        )
    assert len(token_ids) == len(prompts)
    assert all(len(seq) == _SINGLE_LORA_MAX_TOKENS for seq in token_ids)
    assert all(len(steps) == _SINGLE_LORA_MAX_TOKENS for steps in logprobs)
    return token_ids, logprobs


def _top_two_logprobs(step_logprobs: dict[int, float]) -> list[tuple[int, float]]:
    ranked = sorted(step_logprobs.items(), key=lambda item: item[1], reverse=True)
    assert len(ranked) >= 2, f"Expected at least two logprobs per step, got {step_logprobs}"
    return ranked[:2]


def _assert_same_or_near_tie(
    token_ids_a: list[list[int]],
    token_ids_b: list[list[int]],
    logprobs_a: list[list[dict[int, float]]],
    logprobs_b: list[list[dict[int, float]]],
    label: str,
) -> None:
    """Fail unless each mismatch is a first-token flip between the same top-2 candidates."""
    assert len(token_ids_a) == len(token_ids_b) == len(logprobs_a) == len(logprobs_b)
    for prompt_idx, (seq_a, seq_b) in enumerate(zip(token_ids_a, token_ids_b)):
        if seq_a == seq_b:
            continue
        assert len(seq_a) == len(seq_b), (
            f"{label}: prompt {prompt_idx} output lengths differ: {len(seq_a)} vs {len(seq_b)}"
        )
        first_diff = next(i for i, (token_a, token_b) in enumerate(zip(seq_a, seq_b)) if token_a != token_b)
        token_a, token_b = seq_a[first_diff], seq_b[first_diff]
        step_a = logprobs_a[prompt_idx][first_diff]
        step_b = logprobs_b[prompt_idx][first_diff]
        top2_a = _top_two_logprobs(step_a)
        top2_b = _top_two_logprobs(step_b)
        top2_ids_a = {top2_a[0][0], top2_a[1][0]}
        top2_ids_b = {top2_b[0][0], top2_b[1][0]}
        missing_from_topk = [token for token in (token_a, token_b) if token not in step_a or token not in step_b]
        gap_a = abs(step_a[token_a] - step_a[token_b]) if token_a in step_a and token_b in step_a else None
        gap_b = abs(step_b[token_a] - step_b[token_b]) if token_a in step_b and token_b in step_b else None
        is_near_tie = (
            not missing_from_topk
            and top2_ids_a == {token_a, token_b}
            and top2_ids_b == {token_a, token_b}
            and gap_a is not None
            and gap_b is not None
            and gap_a < _NEAR_TIE_LOGPROB_MARGIN
            and gap_b < _NEAR_TIE_LOGPROB_MARGIN
        )
        if is_near_tie:
            assert gap_a is not None and gap_b is not None
            warnings.warn(
                f"{label}: prompt {prompt_idx} first differs at token {first_diff}; "
                f"accepting BF16 top-2 near-tie {token_a} vs {token_b} with margins "
                f"{gap_a:.4f}/{gap_b:.4f} nats < {_NEAR_TIE_LOGPROB_MARGIN:.4f}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        raise AssertionError(
            f"{label}: prompt {prompt_idx} diverged at token {first_diff} without a BF16 top-2 near-tie: "
            f"tokens=({token_a}, {token_b}), top2_a={top2_a}, top2_b={top2_b}, "
            f"margins=({gap_a}, {gap_b}), threshold={_NEAR_TIE_LOGPROB_MARGIN} nats, "
            f"missing_from_top{_NEAR_TIE_TOP_K}={missing_from_topk}, "
            f"token_ids_a={seq_a}, token_ids_b={seq_b}"
        )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Single-slot Triton LoRA requires Ascend A2/A3",
)
@pytest.mark.e2e_model("Qwen/Qwen3-0.6B")
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="lora,aclgraph",
    parallel="TP",
    deploy="pd_mix",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.7)
def test_single_lora_triton_v2_aclgraph_alternating_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alternating LoRA-active and base-only batches under V2 + torch.compile."""
    # Bound OpenMP threads in spawned engine workers, matching the vllm-ascend
    # images' default on CI hosts where CPU quota can otherwise be throttled.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "1")

    adapter_dir = _write_qwen3_qkv_lora(tmp_path / "qwen3-0.6b-qkv-r8")
    lora_req = LoRARequest("qkv-r8", 1, adapter_dir)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=_SINGLE_LORA_MAX_TOKENS,
        ignore_eos=True,
        logprobs=_NEAR_TIE_TOP_K,
    )

    common_kwargs: dict[str, Any] = {
        "dtype": "bfloat16",
        "enable_lora": True,
        "max_loras": 1,
        "max_lora_rank": LORA_RANK,
        "max_model_len": 512,
        "max_num_batched_tokens": 512,
        "max_num_seqs": 4,
        "gpu_memory_utilization": 0.7,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "seed": 7,
    }

    with VllmRunner(
        _SINGLE_LORA_MODEL_PATH,
        enforce_eager=False,
        compilation_config={
            "mode": CompilationMode.VLLM_COMPILE,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4],
        },
        worker_extension_cls=f"{__name__}.SingleLoraV2AuditWorker",
        **common_kwargs,
    ) as runner:
        llm = runner.model
        initial = llm.collective_rpc("single_lora_v2_audit", args=("install",))[0]
        try:
            assert initial["compilation_mode"] == str(CompilationMode.VLLM_COMPILE), (
                f"Expected torch.compile (VLLM_COMPILE) to be enabled, got {initial['compilation_mode']!r}"
            )
            # Upstream vLLM captures [0, max_loras + 1] when specialize_active_lora=False
            # (bucket 2 for max_loras=1) and [0, 1] when specialize_active_lora=True.
            captured_cases = set(initial["captured_lora_cases"])
            lora_cases = sorted(case for case in captured_cases if case > 0)
            assert 0 in captured_cases and lora_cases, (
                f"Expected both base (0) and LoRA (>0) ACLGraphs captured, got {initial['captured_lora_cases']}"
            )
            assert 3 * LORA_RANK in initial["triton_workspace_ranks"], (
                "Expected single-slot Triton LoRA capture for packed QKV "
                f"(rank={3 * LORA_RANK}), got workspaces={initial['triton_workspace_ranks']}"
            )

            # Cycle 1: LoRA-active -> base-only; Cycle 2: LoRA-active -> base-only.
            llm.collective_rpc("single_lora_v2_audit", args=("reset",))
            lora_1, lora_1_lp = _generate_tokens_and_logprobs(llm, _SINGLE_LORA_PROMPTS, sampling_params, lora_req)
            lora_1_snap = llm.collective_rpc("single_lora_v2_audit", args=("snapshot",))[0]

            llm.collective_rpc("single_lora_v2_audit", args=("reset",))
            base_1, base_1_lp = _generate_tokens_and_logprobs(llm, _SINGLE_LORA_PROMPTS, sampling_params, None)
            base_1_snap = llm.collective_rpc("single_lora_v2_audit", args=("snapshot",))[0]

            llm.collective_rpc("single_lora_v2_audit", args=("reset",))
            lora_2, lora_2_lp = _generate_tokens_and_logprobs(llm, _SINGLE_LORA_PROMPTS, sampling_params, lora_req)
            lora_2_snap = llm.collective_rpc("single_lora_v2_audit", args=("snapshot",))[0]

            llm.collective_rpc("single_lora_v2_audit", args=("reset",))
            base_2, base_2_lp = _generate_tokens_and_logprobs(llm, _SINGLE_LORA_PROMPTS, sampling_params, None)
            base_2_snap = llm.collective_rpc("single_lora_v2_audit", args=("snapshot",))[0]
        finally:
            llm.collective_rpc("single_lora_v2_audit", args=("uninstall",))

    for snap in (lora_1_snap, lora_2_snap):
        assert len(snap["replays"]) >= _SINGLE_LORA_MAX_TOKENS - 1
        assert all(step["mode"] == "FULL" and step["num_active_loras"] in lora_cases for step in snap["replays"]), (
            f"Expected FULL decode replays in LoRA bucket {lora_cases}, got {snap['replays']}"
        )
        assert snap["matmul_calls"] > 0, "Expected LoRA-active prefill to invoke single-slot LoRA linear"

    for snap in (base_1_snap, base_2_snap):
        assert len(snap["replays"]) >= _SINGLE_LORA_MAX_TOKENS - 1
        assert all(step["mode"] == "FULL" and step["num_active_loras"] == 0 for step in snap["replays"]), (
            f"Expected FULL decode replays with num_active_loras=0, got {snap['replays']}"
        )
        assert snap["triton_calls"] == 0 and snap["matmul_calls"] == 0, (
            "Base-only batch must skip LoRA compute inside compiled lora_linear "
            f"(triton_calls={snap['triton_calls']}, matmul_calls={snap['matmul_calls']})"
        )

    assert lora_1 != base_1, "Synthetic QKV LoRA adapter did not change greedy outputs"
    _assert_same_or_near_tie(
        lora_1,
        lora_2,
        lora_1_lp,
        lora_2_lp,
        "Alternating LoRA-active cycles",
    )
    _assert_same_or_near_tie(
        base_1,
        base_2,
        base_1_lp,
        base_2_lp,
        "Alternating base-only cycles",
    )

    with VllmRunner(_SINGLE_LORA_MODEL_PATH, enforce_eager=True, **common_kwargs) as ref_runner:
        base_eager, base_eager_lp = _generate_tokens_and_logprobs(
            ref_runner.model, _SINGLE_LORA_PROMPTS, sampling_params, None
        )

    _assert_same_or_near_tie(
        base_1,
        base_eager,
        base_1_lp,
        base_eager_lp,
        "Compiled FULL_DECODE_ONLY base-only vs eager base reference",
    )


def format_chatml_messages(prompt: str):
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]


@pytest.mark.e2e_model("Qwen/Qwen3-0.6B")
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="lora,multi_lora,runtime_lora",
    parallel="TP",
    deploy="pd_mix",
    hardware="A2",
    quantization="BF16",
    graph_mode="eager",
)
@patch.dict("os.environ", {"VLLM_USE_MODELSCOPE": "False"})
def test_multi_loras_with_tp_sync():
    lora_name_id_map = {}
    increase_lora_id = 0

    def make_add_lora_request(name: str, path: str):
        nonlocal increase_lora_id
        increase_lora_id += 1
        lora_name_id_map[name] = increase_lora_id

        return LoRARequest(
            lora_name=name,
            lora_int_id=increase_lora_id,
            lora_path=path,
        )

    vllm_model = VllmRunner(
        MODEL_PATH,
        enable_lora=True,
        # dtype="half",
        max_loras=2,  # ensure max_loras < max_cpu_loras
        max_lora_rank=LORA_RANK,
        max_model_len=512,
        gpu_memory_utilization=0.9,
        enforce_eager=True,
        # tensor_parallel_size=2,  # ensure tp >= 2
        max_cpu_loras=4,  # ensure max_cpu_loras >= 2
    )
    llm = vllm_model.model

    def run_check_lora(fn, args, expected: list):
        fn(args)
        assert set(llm.llm_engine.list_loras()) == set(expected)

    # simulate add loras with CLI args
    # likes: `--lora-modules Alice=/path/to/Alice Bob=/path/to/Bob`
    run_check_lora(
        llm.llm_engine.add_lora,
        make_add_lora_request("Alice", LORA_NAME_PATH_MAP["Alice"]),
        [1],
    )
    run_check_lora(
        llm.llm_engine.add_lora,
        make_add_lora_request("Bob", LORA_NAME_PATH_MAP["Bob"]),
        [1, 2],
    )
    run_check_lora(
        llm.llm_engine.add_lora,
        make_add_lora_request("Cat", LORA_NAME_PATH_MAP["Cat"]),
        [1, 2, 3],
    )

    # set temperature = 0 for greedy search
    sampling_params = SamplingParams(temperature=0, max_tokens=64)

    def call_llm_get_outputs(prompt: str, lora_name: str):
        lora_request = LoRARequest(
            lora_name=lora_name,
            lora_int_id=lora_name_id_map[lora_name],
            lora_path=LORA_NAME_PATH_MAP[lora_name],
        )
        messages = format_chatml_messages(prompt)
        outputs = llm.chat(
            [messages],
            sampling_params,
            chat_template_kwargs={"enable_thinking": False},  # for those loras, ensure enable_thinking=False
            lora_request=lora_request,
            use_tqdm=False,
        )
        output_text = outputs[0].outputs[0].text
        return output_text

    def reload_lora(name: str):
        """
        reload a lora to simulate the case:
        setting `VLLM_ALLOW_RUNTIME_LORA_UPDATING=true`
        for dynamic lora loading and unloading
        """
        remove_lora_response = llm.llm_engine.remove_lora(lora_id=lora_name_id_map[name])

        add_lora_response = llm.llm_engine.add_lora(make_add_lora_request(name, LORA_NAME_PATH_MAP[name]))

        print(f"{remove_lora_response=}, {add_lora_response=}")

    def check_outputs(outputs: str, expected: str, prompt: str):
        print(f"{prompt=}.\n{expected=}\n{outputs=}")
        print("\n----------------------------\n")
        assert outputs == expected

    for prompt, expected_output in zip(LORA_TEST_PROMPTS, LORA_TEST_EXPECTED):
        output_text = call_llm_get_outputs(prompt, "Alice")
        check_outputs(output_text, expected_output, prompt)

        # call Bob, ignore what it is output
        call_llm_get_outputs(prompt, "Bob")
        print("After call Bob:")

        # call Alice
        output_text = call_llm_get_outputs(prompt, "Alice")
        check_outputs(output_text, expected_output, prompt)

        # reload Bob Lora
        reload_lora("Bob")
        print("After reload Bob:")

        # call Alice
        output_text = call_llm_get_outputs(prompt, "Alice")
        check_outputs(output_text, expected_output, prompt)

        # reload Alice Lora
        reload_lora("Alice")
        print("After reload Alice:")

        output_text = call_llm_get_outputs(prompt, "Alice")
        check_outputs(output_text, expected_output, prompt)
