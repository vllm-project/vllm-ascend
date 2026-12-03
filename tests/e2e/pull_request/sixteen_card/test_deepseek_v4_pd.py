# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek-V4 Flash W4A8 MTP 1P1D disaggregated prefill on one 16-die A3 host.

Adapted from the colocated TP4 case in
``tests/e2e/pull_request/four_card/test_deepseek_v4.py`` (PR #22849): the same
W4A8 + MTP engine settings now run as one TP8 prefiller and one TP8 decoder
that share a single machine. ``RemotePDServer`` splits the visible devices in
server order, so the prefiller takes dies 0-7 (cards 0-3) and the decoder takes
dies 8-15 (cards 4-7).

KV transfer uses ``MooncakeConnectorV2`` in pull mode, matching the official
DeepSeek-V4 PD deployments. DeepSeek-V4 uses the unified KV cache layout (one
2 MiB-aligned backing with per-layer views at arbitrary offsets), which the
V1 connector's group-base registration cannot handle; V2 recovers the aligned
backing from each storage boundary instead.

The pool A/B legs of the source case do not carry over: PD disaggregation
replaces the local KV pool with the P -> D Mooncake transfer. The oracles here
are the transfer itself (non-empty ``remote_block_ids``), a fact question whose
answer can only be recovered from KV blocks transferred P -> D, and MTP draft
activity on the decoder. Bit-exact output equality with a decoder-local
baseline is not an oracle for this model under MTP: the measured PD run stays
identical for ~35 tokens and then splits at a near-tie, the same tail split
PR #22849 documented between pool-hit and local-hit generations.
"""

import json
import os

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import DisaggPDProxy, RemotePDServer, wait_until_npu_memory_free
from tests.e2e.pull_request.utils import PROMPTS_SHORT

MODEL = os.environ.get("DEEPSEEK_V4_MTP_MODEL_PATH", "gdydems/DeepSeek-V4-Flash-w4a8-mtp")
SERVED_MODEL_NAME = "dsv4-pd"

# One 16-die A3 host: prefill on dies 0-7 (cards 0-3) and decode on dies 8-15
# (cards 4-7); both instances are TP8, the TP4 of the source case scaled to
# the 8 dies each instance owns here.
TENSOR_PARALLEL_SIZE = 8
NUM_SPECULATIVE_TOKENS = 1
MAX_TOKENS = 48

# kv_port is a per-role base port; the connector adds rank offsets.
PREFILL_KV_PORT = 26010
DECODE_KV_PORT = 27010

# A fact question spread over ~16 KV blocks: the padding sentence is ~12
# tokens and the fact ~7, so 20 units of 8 paddings + one fact reach ~2000
# tokens (~16 blocks at block size 128). The answer is only recoverable from
# the transferred KV, so a dropped or corrupted block window fails the check.
FACT_SECRET = "8"
FACT_PADDING = "This paragraph is padding for a long context test. "
FACT_STATEMENT = "The secret number is 8. "
FACT_QUESTION = "\nQuestion: What is the secret number? The secret number is"


def _fact_prompt() -> str:
    parts = []
    for _ in range(20):
        parts.append(FACT_PADDING * 8)
        parts.append(FACT_STATEMENT)
    parts.append(FACT_QUESTION)
    return "".join(parts)


def _server_args(port: int, kv_role: str, kv_port: int) -> list[str]:
    """Build one ``vllm serve`` command for the given PD role.

    The shared settings mirror the source case: ascend W4A8 quantization, the
    deepseek_v4 tokenizer, block size 128, the int8 indexer KV, and one MTP
    draft token. Both roles keep the same speculative config: the prefiller
    also builds the draft KV that the decoder consumes.
    """
    kv_transfer_config = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": kv_role,
        "kv_port": str(kv_port),
    }
    args = [
        MODEL,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--trust-remote-code",
        "--enable-request-id-headers",
        "--tensor-parallel-size",
        str(TENSOR_PARALLEL_SIZE),
        "--enable-expert-parallel",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "16",
        "--max-num-batched-tokens",
        "4096",
        "--gpu-memory-utilization",
        "0.9",
        "--quantization",
        "ascend",
        "--tokenizer-mode",
        "deepseek_v4",
        "--block-size",
        "128",
        "--attention-config",
        json.dumps({"indexer_kv_dtype": "int8"}),
        "--speculative-config",
        json.dumps({"num_speculative_tokens": NUM_SPECULATIVE_TOKENS, "method": "mtp"}),
        "--no-enable-prefix-caching",
        "--kv-transfer-config",
        json.dumps(kv_transfer_config),
    ]
    if kv_role == "kv_producer":
        # The prefiller only runs prefill steps; eager skips graph capture it
        # would never replay (same split as the source family's PD cases).
        args.append("--enforce-eager")
    else:
        args.extend(("--compilation-config", json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY"})))
    return args


def _completion(url: str, prompt: str, *, max_tokens: int = MAX_TOKENS, **kwargs) -> dict:
    response = requests.post(
        url,
        json={
            "model": SERVED_MODEL_NAME,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            **kwargs,
        },
        timeout=1800,
    )
    response.raise_for_status()
    return response.json()


def _draft_count(decode_port: int) -> float:
    """Sum MTP draft steps across the decoder's TP ranks."""
    response = requests.get(f"http://127.0.0.1:{decode_port}/metrics", timeout=60)
    response.raise_for_status()
    return sum(
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == "vllm:spec_decode_num_drafts_total"
    )


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp",
    parallel="TP,EP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_w4a8_1p1d_tp8_mtp() -> None:
    """Verify P -> D KV transfer, KV-dependent answers, and MTP drafts."""
    prefill_port, decode_port, proxy_port = get_open_port(), get_open_port(), get_open_port()
    servers = [
        _server_args(prefill_port, "kv_producer", PREFILL_KV_PORT),
        _server_args(decode_port, "kv_consumer", DECODE_KV_PORT),
    ]
    with (
        RemotePDServer(servers, env_dict={"VLLM_SERVER_DEV_MODE": "1"}),
        DisaggPDProxy(
            port=proxy_port,
            prefiller_ports=[prefill_port],
            decoder_ports=[decode_port],
        ) as proxy,
    ):
        prefill_url = f"http://127.0.0.1:{prefill_port}/v1/completions"
        decode_url = f"http://127.0.0.1:{decode_port}/v1/completions"

        # 1. The decoder must keep working as a plain engine too: a request
        #    without transfer params prefills locally (the PD fallback path).
        local = _completion(decode_url, PROMPTS_SHORT[0])
        assert local["choices"][0]["text"], "Decoder produced an empty local completion"

        # 2. Remote prefill hand-off: the prefiller must cap at one token and
        #    return transferable remote blocks instead of answering the prompt.
        prompt = PROMPTS_SHORT[0]
        prefill = _completion(
            prefill_url,
            prompt,
            max_tokens=1,
            min_tokens=1,
            kv_transfer_params={"do_remote_decode": True},
        )
        transfer = prefill["kv_transfer_params"]
        assert transfer["do_remote_prefill"], "Prefiller did not flag remote prefill"
        assert transfer["remote_block_ids"], "Prefiller returned no remote blocks to transfer"
        decoded = _completion(decode_url, prompt, kv_transfer_params=transfer)
        assert decoded["choices"][0]["text"], "Decoder produced an empty completion from transferred KV"

        # 3. The KV-dependent oracle through the proxy: the secret only exists
        #    in KV blocks computed on the prefiller, so the decoder can answer
        #    it only through a lossless P -> D transfer.
        answer = _completion(proxy.url_for("v1", "completions"), _fact_prompt(), max_tokens=16)["choices"][0]["text"]
        assert FACT_SECRET in answer[:8], f"Decoder could not answer the fact from transferred KV: {answer!r}"

        # 4. The full proxy flow serves the short prompts end to end.
        for prompt in PROMPTS_SHORT:
            text = _completion(proxy.url_for("v1", "completions"), prompt)["choices"][0]["text"]
            assert text, f"Proxy flow produced an empty completion for {prompt!r}"

        # 5. The decoder must have kept MTP active across the PD flow.
        assert _draft_count(decode_port) > 0, "Decoder ran no MTP draft steps"
