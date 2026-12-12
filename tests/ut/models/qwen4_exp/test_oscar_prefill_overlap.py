# SPDX-License-Identifier: Apache-2.0
"""Check the QSA stream dependency and the serial fallback without an NPU."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.models.qwen4_exp import qsa


@pytest.mark.parametrize("case", ["pure", "disabled", "decode", "mixed", "small", "capture", "cpu"])
def test_prefill_oscar_stream_order(case):
    order = []
    rows = 4 if case == "small" else 8192
    plan = None if case == "decode" else SimpleNamespace(decode_spans=((0, 4),) if case == "mixed" else ())
    main = SimpleNamespace(num_actual_tokens=rows, qsa_request_plan=plan, slot_mapping=None)
    raw = SimpleNamespace(num_actual_tokens=rows, token_to_req=None, logical_positions=None, seq_lens=None)
    context = SimpleNamespace(attn_metadata={"main": main, "raw": raw})

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, source):
            order.append(f"{self.name} waits {source.name}")

    primary, aux = Stream("main"), Stream("aux")
    npu = SimpleNamespace(
        is_current_stream_capturing=lambda: case == "capture",
        current_stream=lambda: primary,
        stream=lambda stream: nullcontext(stream),
    )

    class Tensor:
        device = SimpleNamespace(type="cpu" if case == "cpu" else "npu")

        def record_stream(self, stream):
            order.append(f"record {stream.name}")

    class Indexer:
        raw_key_cache = SimpleNamespace(prefix="raw")
        output_width = 4

        def __call__(self, *args, **kwargs):
            order.append("index")
            return SimpleNamespace(shape=(rows, self.output_width)), None

    result = (Tensor(), Tensor(), Tensor())

    def rotate(*args):
        order.append("rotate")
        return result

    def write(layer, key, value, *args):
        assert (key, value) == result[1:]
        order.append("write")

    def attend(layer, query, *args, **kwargs):
        assert query is result[0]
        assert kwargs["current_kv"] == result[1:]
        order.append("attend")

    owner = SimpleNamespace(
        _overlap_prefill_oscar=case != "disabled",
        layer_name="main",
        hisparse_cache=None,
        kv_cache=(SimpleNamespace(numel=lambda: 1),),
        indexer=Indexer(),
        topk_indices_buffer=(),
        impl=SimpleNamespace(do_kv_cache_update=write, forward=attend),
    )
    with patch.multiple(
        qsa,
        torch=SimpleNamespace(npu=npu),
        get_forward_context=lambda: context,
        wait_for_kv_layer_from_connector=lambda name: None,
        maybe_save_kv_layer_to_connector=lambda name, cache: None,
        attention_transfer_window=nullcontext,
        attention_calculation_stream=lambda: aux,
        rotate_oscar_qkv=rotate,
        restore_oscar_output_=lambda *args: None,
    ):
        qsa.AscendQwen4ExpQSAAttention._run_qsa(owner, None, None, Tensor(), Tensor(), Tensor(), Tensor())
    if case == "pure":
        expected = ["aux waits main"] + ["record aux"] * 3 + ["rotate", "index", "main waits aux"] + ["record main"] * 3
    else:
        expected = ["index", "rotate"]
    assert order == [*expected, "write", "attend"]
