# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import json
import sys
from threading import Barrier

import pytest

from benchmarks import benchmark_glm5_mrv as bench


def test_staggered_clients_use_batch_windows_and_per_request_latency():
    rows = [
        dict(start=0, first=1, last=8, end=10),
        dict(start=1, first=4, last=18, end=20),
    ]
    assert bench.metrics(rows, 32, 8) == pytest.approx(
        dict(ttft_ms=2000, tpot_ms=1500, e2e_ms=14500, prefill_tps=16, decode_tps=14 / 17, output_tps=0.8)
    )


def test_stream_rejects_missing_token_despite_matching_usage(monkeypatch):
    data = (
        b'data: {"id":"r1","choices":[{"index":0,"token_ids":[7],"finish_reason":"length"}]}\n\n'
        b'data: {"id":"r1","choices":[],"usage":{"prompt_tokens":32,"completion_tokens":2}}\n\n'
        b"data: [DONE]\n\n"
    )
    monkeypatch.setattr(bench.HTTP, "open", lambda *a, **kw: io.BytesIO(data))
    with pytest.raises(RuntimeError, match="1 output IDs"):
        bench.stream("http://localhost/v1/completions", 32, 2, Barrier(1))


def test_short_matrix_excludes_warmups_and_preserves_client_results(monkeypatch, capsys):
    completions: list[dict] = []

    def respond(request, timeout):
        if isinstance(request, str):
            count = len(completions)
            return io.BytesIO(
                (
                    f'vllm:request_decode_time_seconds_count{{engine="0"}} {count}\n'
                    f'vllm:request_prefill_time_seconds_sum{{engine="0"}} {count / 4}\n'
                    'vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_waiting{engine="0"} 0\n'
                ).encode()
            )
        body = json.loads(request.data)
        completions.append(body)
        return io.BytesIO(
            b'data: {"id":"r","choices":[{"index":0,"token_ids":[0]}]}\n\n'
            b'data: {"id":"r","choices":[{"index":0,"token_ids":[1,2,3,4,5,6,7],"finish_reason":"length"}]}\n\n'
            b'data: {"id":"r","choices":[],"usage":{"prompt_tokens":32,"completion_tokens":8}}\n\n'
            b"data: [DONE]\n\n"
        )

    monkeypatch.setattr(bench.HTTP, "open", respond)
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: "/ 0 60000 / 65536\n" * 8)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--short", "--repeats", "1"])
    bench.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(completions) == 14 and [len(row["requests"]) for row in rows] == [1, 2, 4]
    assert all(len(req["prompt"]) == 32 and req["ignore_eos"] and req["max_tokens"] == 8 for req in completions)
    assert all(row["engine_prefill_ms"] == 250 and row["hbm_peak_mib"] == 60000 for row in rows)
    assert all(r["token_ids"] == list(range(8)) for row in rows for r in row["requests"])
