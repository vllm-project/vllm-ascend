# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path
from typing import Any

import pytest
from vllm.tokenizers import get_tokenizer
from vllm.transformers_utils.utils import maybe_model_redirect

from tests.e2e.pull_request.ascendstore_v1_benchmark import (
    CONCURRENCY,
    MODEL,
    OUTPUT_TOKEN_COUNT,
    PROMPT_TOKEN_COUNT,
    REQUEST_COUNT,
    ROUNDS_PER_RUN,
    SUMMARY_METRICS,
    assert_prompt_sources,
    compare_runs,
    make_requests,
    reset_prefix_cache,
    run_benchmark,
    write_report,
)
from tests.e2e.pull_request.one_card.v1_rewrite.mooncake_server import serve_mooncake


@pytest.mark.e2e_model(MODEL)
def test_whole_block_serving_performance(tmp_path: Path) -> None:
    model = maybe_model_redirect(MODEL)
    tokenizer = get_tokenizer(model)
    inputs = make_requests(tokenizer, "benchmark")
    warmup = make_requests(tokenizer, "warmup", count=CONCURRENCY)
    connectors = (("production", "AscendStoreConnector"), ("rewrite", "AscendStoreRewriteConnector"))
    report: dict[str, Any] = {
        "model": MODEL,
        "prompt_tokens": PROMPT_TOKEN_COUNT,
        "output_tokens": OUTPUT_TOKEN_COUNT,
        "requests_per_phase": REQUEST_COUNT,
        "concurrency": CONCURRENCY,
        "rounds_per_run": ROUNDS_PER_RUN,
        "runs": [],
    }
    try:
        for run, (name, connector) in enumerate(connectors + connectors[::-1], start=1):
            rows: list[dict[str, Any]] = []
            report["runs"].append({"run": run, "implementation": name, "measurements": rows})
            with serve_mooncake(
                tmp_path,
                model,
                connector,
                max_len=16384,
                max_seqs=CONCURRENCY,
                pool_bytes=32 << 30,
                buffer_bytes=1 << 30,
            ) as server:
                for round_index in range(ROUNDS_PER_RUN + 1):
                    batch = inputs if round_index else warmup
                    # Each server owns a private loopback Mooncake master. Both resets are outside serving time.
                    reset_prefix_cache(server, external=True)
                    cold = run_benchmark(server, tokenizer, batch)
                    assert_prompt_sources(cold, external=False, request_count=len(batch))
                    reset_prefix_cache(server, external=False)
                    warm = run_benchmark(server, tokenizer, batch)
                    assert_prompt_sources(warm, external=True, request_count=len(batch))
                    if round_index:
                        rows.append({"round": round_index, "cold_store": cold, "external_load": warm})
        report["comparisons"] = compare_runs(report["runs"], candidate_name="rewrite")
    finally:
        for run_data in report["runs"]:
            for row in run_data["measurements"]:
                for phase in ("cold_store", "external_load"):
                    row[phase] = {key: row[phase][key] for key in (*SUMMARY_METRICS, "prompt_tokens_by_source")}
        write_report(tmp_path / "ascendstore-rewrite-performance.json", "ASCENDSTORE_REWRITE_PERFORMANCE", report)
