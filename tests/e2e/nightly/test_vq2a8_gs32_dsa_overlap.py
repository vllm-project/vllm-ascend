# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in TP4 real-weight DSA overlap/eager/graph parity and cache recovery.

Four isolated children use the same prompts and native FFN artifacts. This is
a correctness gate, not evidence of a TPOT improvement or a default-on policy.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.nightly.test_vq2a8_gs32_ep import (
    BATCH_SMOKE_MIXED_OUTPUT_TOKENS,
    GS32EPWorkerExtension,
    batch_runner_options,
    check_batch_graph_progress,
    check_full_ffn_evidence,
    check_inventory,
    compare_batch_waves,
    graph_state,
    variant_environment,
)
from tests.e2e.nightly.test_vq2a8_gs32_full_graph import CHILD_TIMEOUT_SECONDS, OUTPUT_TOKENS, REPO_ROOT
from tests.e2e.nightly.vq2a8_gs32_helpers import checkpoint_inventory

MODULE_NAME = "tests.e2e.nightly.test_vq2a8_gs32_dsa_overlap"
TP_SIZE = 4
MAX_CONTEXT = 17408
KV_CACHE_BYTES = 16 * 1024**3
# Cross the C128 boundary, exercise padding/B64, grow history, then reuse the
# same graph buckets and cache for the original short inputs again.
REQUEST_WAVES = ((1, 127), (1, 1024), (3, 127), (64, 127), (1, 16384), (1, 127), (64, 127))
VARIANTS = (("fused", False), ("fused", True), ("full_graph", False), ("full_graph", True))


class GS32DSAOverlapWorkerExtension(GS32EPWorkerExtension):
    """Include instantiated attention implementations in the graph-state RPC."""

    def vq2a8_gs32_ep_state(self):
        from vllm_ascend.attention.dsa_v1 import AscendDSAImpl

        state = GS32EPWorkerExtension.vq2a8_gs32_ep_state(self)
        state["dsa_layers"] = [
            {
                "name": name,
                "overlap": module.impl.multistream_dsv4_dsa_overlap,
                "compress_ratio": module.impl.compress_ratio,
            }
            for name, module in self.model_runner.get_model().named_modules()
            if isinstance(getattr(module, "impl", None), AscendDSAImpl)
        ]
        return state


def check_attention_modes(states, layer_count, overlap):
    for state in states:
        assert len(state["dsa_layers"]) == layer_count, "Missing DSA implementation evidence."
        assert all(layer["overlap"] is overlap for layer in state["dsa_layers"])
        assert any(layer["compress_ratio"] > 1 for layer in state["dsa_layers"]), "No compressor overlap was exercised."


def runner_options(execution, overlap):
    options = batch_runner_options(execution, TP_SIZE)
    options.update(
        max_model_len=MAX_CONTEXT,
        max_num_batched_tokens=8192,
        kv_cache_memory_bytes=KV_CACHE_BYTES,
        enable_chunked_prefill=True,
        worker_extension_cls=f"{MODULE_NAME}.GS32DSAOverlapWorkerExtension",
    )
    options["additional_config"].update(
        multistream_dsv4_dsa_overlap=overlap,
        multistream_overlap_shared_expert=False,
    )
    return options


def run_variant(model, execution, overlap, output):
    # Keep NPU initialization out of pytest's controlling process.
    from vllm import SamplingParams

    from tests.e2e.conftest import VllmRunner

    config, _, entries = checkpoint_inventory(model)
    report = {
        "execution": execution,
        "dsa_overlap": overlap,
        "tp_size": TP_SIZE,
        "waves": [],
        "scope": "DSA overlap correctness with real native FFN; not a performance benchmark",
    }
    options = runner_options(execution, overlap)
    report["engine_options"] = options
    with VllmRunner(str(model), **options) as runner:
        llm = runner.model
        previous = graph_state(llm, TP_SIZE, expected_version=2)
        check_inventory(previous, config, TP_SIZE, entries)
        check_attention_modes(previous, len(entries), overlap)
        seeds = [
            llm.get_tokenizer().encode(text, add_special_tokens=False)
            for text in ("Explain gravity.", "Explain light.")
        ]
        assert all(seeds)
        waves = [(tokens, (OUTPUT_TOKENS,) * batch) for batch, tokens in REQUEST_WAVES]
        waves.append((127, BATCH_SMOKE_MIXED_OUTPUT_TOKENS))
        for input_tokens, lengths in waves:
            prompts = [
                (seeds[index % len(seeds)] * (input_tokens // len(seeds[index % len(seeds)]) + 1))[:input_tokens]
                for index in range(len(lengths))
            ]
            params = [
                SamplingParams(temperature=0, max_tokens=count, min_tokens=count, ignore_eos=True, seed=0, logprobs=5)
                for count in lengths
            ]
            results = llm.generate([{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False)
            assert len(results) == len(lengths)
            records = []
            for result, prompt, length in zip(results, prompts, lengths, strict=True):
                assert result.finished and len(result.outputs) == 1 and list(result.prompt_token_ids) == prompt
                completion = result.outputs[0]
                assert len(completion.token_ids) == length and completion.logprobs is not None
                records.append(
                    {
                        "prompt_token_ids": prompt,
                        "token_ids": list(completion.token_ids),
                        "logprobs": [
                            {str(token): value.logprob for token, value in row.items()} for row in completion.logprobs
                        ],
                    }
                )
            current = graph_state(llm, TP_SIZE, expected_version=2)
            check_attention_modes(current, len(entries), overlap)
            check_batch_graph_progress(
                execution, previous, current, len(entries), len(lengths), mixed_lengths=len(set(lengths)) != 1
            )
            check_full_ffn_evidence(current, execution)
            report["waves"].append(
                {"batch": len(lengths), "output_lengths": list(lengths), "requests": records, "graph_state": current}
            )
            previous = current
            output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        for original, recovered in ((0, 5), (3, 6)):
            compare_batch_waves([report["waves"][recovered]], [report["waves"][original]])
    report["status"] = "complete"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def test_gs32_tp4_dsa_overlap_matches_single_stream_and_eager(request, tmp_path):
    values = {name: request.config.getoption(flag, default=None) for name, flag in (("model", "--vq2a8-model"),)}
    if not values["model"]:
        pytest.skip(
            "Pass real GS32 weights and an installed grouped operator; this opt-in test requires four visible NPUs."
        )
    assert all(values.values())
    paths = {name: Path(value).resolve(strict=True) for name, value in values.items()}
    reports = {}
    for execution, overlap in VARIANTS:
        label = f"{execution}-dsa-{int(overlap)}"
        output, log = tmp_path / f"{label}.json", tmp_path / f"{label}.log"
        command = [
            sys.executable,
            "-u",
            "-m",
            MODULE_NAME,
            "--execution",
            execution,
            "--output",
            str(output),
            "--dsa-overlap" if overlap else "--no-dsa-overlap",
        ]
        for name, path in paths.items():
            command.extend([f"--{name}", str(path)])
        with log.open("w", encoding="utf-8") as stream:
            child = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env={**variant_environment(os.environ), "VLLM_USE_V2_MODEL_RUNNER": "1"},
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=CHILD_TIMEOUT_SECONDS,
            )
        assert child.returncode == 0, f"{label} failed; see {log}\n{log.read_text(encoding='utf-8')[-16000:]}"
        reports[(execution, overlap)] = json.loads(output.read_text(encoding="utf-8"))
        assert reports[(execution, overlap)]["status"] == "complete"
    reference = reports[("fused", False)]["waves"]
    for report in reports.values():
        compare_batch_waves(report["waves"], reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--execution", choices=("fused", "full_graph"), required=True)
    parser.add_argument("--dsa-overlap", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    run_variant(args.model, args.execution, args.dsa_overlap, args.output)
