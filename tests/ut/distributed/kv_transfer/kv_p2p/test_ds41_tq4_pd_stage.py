# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the DeepSeek-V4.1 BF16 -> TQ4 pull staging."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.ds41_tq4_pd_stage import (
    TQ4PullConverter,
    _is_tq4,
    _rows,
    collect_page_planes,
)
from vllm_ascend.quantization.methods.kv_cache.turboquant import (
    HEAD_DIM,
    SLOT_BYTES,
    TURBOQUANT_CACHE_DTYPE,
)


def _tq4_spec(*, block_size=256, tokens_per_state=2):
    return SimpleNamespace(
        cache_dtype_str=TURBOQUANT_CACHE_DTYPE,
        head_size=SLOT_BYTES,
        block_size=block_size,
        tokens_per_state=tokens_per_state,
        unpadded_page_size_bytes=0,
    )


def _group(names, *, spec=None, inner=None):
    if inner is not None:
        spec = SimpleNamespace(kv_cache_specs=inner)
    return SimpleNamespace(layer_names=list(names), kv_cache_spec=spec)


class _CopyEngine:

    def __init__(self):
        self.calls = []

    def batch_transfer_sync_read(self, session, buffers, peers, lengths):
        self.calls.append((session, list(buffers), list(peers), list(lengths)))
        for buffer, peer, length in zip(buffers, peers, lengths):
            ctypes.memmove(buffer, peer, length)
        return 0


def test_collect_page_planes_reads_inner_and_group_specs():
    a = SimpleNamespace(unpadded_page_size_bytes=10)
    b = SimpleNamespace(unpadded_page_size_bytes=20)
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            _group(["a"], inner={"a": a}),
            _group(["b"], spec=b),
        ]
    )
    pages = [SimpleNamespace(placements=[("a", 0), ("b", 4)])]
    assert collect_page_planes(kv_cache_config, pages) == [{"a": [0, 10], "b": [4, 20]}]


def test_rows_and_tq4_detection_follow_the_page_spec():
    spec = _tq4_spec(block_size=256, tokens_per_state=2)
    assert _is_tq4(spec)
    assert _rows(spec) == 128
    assert not _is_tq4(SimpleNamespace(cache_dtype_str="int8", head_size=SLOT_BYTES))


def test_applies_routes_any_tq4_layer_to_the_converter():
    spec = _tq4_spec(block_size=128, tokens_per_state=1)
    converter = TQ4PullConverter.__new__(TQ4PullConverter)
    converter.spec_of = {"long": spec}
    converter.tq4_names = {"long"}
    converter.enabled = True
    full = _rows(spec) * HEAD_DIM * 2
    assert converter.applies([{"long": (0, full)}])
    # A mismatched TQ4 source plane must still route to transfer(), where it
    # fails fast instead of silently using a verbatim copy.
    assert converter.applies([{"long": (0, full - 2)}])
    assert not converter.applies([])
    converter.tq4_names = set()
    assert not converter.applies([{"long": (0, full)}])
    converter.tq4_names = {"long"}
    converter.enabled = False
    assert not converter.applies([{"long": (0, full)}])


def test_transfer_copies_non_tq4_planes_verbatim():
    spec = SimpleNamespace(cache_dtype_str="bfloat16", head_size=512, block_size=128, tokens_per_state=1)
    source = torch.arange(32, dtype=torch.uint8)
    destination = torch.zeros_like(source)
    converter = TQ4PullConverter.__new__(TQ4PullConverter)
    converter.local = {"swa": (0, 0, source.numel())}
    converter.spec_of = {"swa": spec}
    converter.tq4_names = set()
    converter.enabled = True
    converter._logged = True
    engine = _CopyEngine()
    converted = converter.transfer(
        engine,
        "session",
        [source.data_ptr()],
        [{"swa": (0, source.numel())}],
        [source.numel()],
        [destination.data_ptr()],
        [destination.numel()],
        [("swa", [(0, 0)])],
    )
    assert converted == 0
    assert engine.calls
    torch.testing.assert_close(destination, source)


def test_transfer_rejects_mismatched_tq4_source_plane():
    rows = 4
    spec = _tq4_spec(block_size=rows, tokens_per_state=1)
    source_bytes = rows * HEAD_DIM * 2
    converter = TQ4PullConverter.__new__(TQ4PullConverter)
    converter.local = {"long": (0, 0, 0)}
    converter.spec_of = {"long": spec}
    converter.tq4_names = {"long"}
    converter.enabled = True
    converter._logged = True
    converter.kv_caches = {"long": (torch.zeros(1, rows, SLOT_BYTES, dtype=torch.uint8),)}
    with pytest.raises(ValueError, match="source plane mismatch"):
        converter.transfer(
            SimpleNamespace(),
            "session",
            [source_bytes],
            [{"long": (0, source_bytes - 2)}],
            [source_bytes],
            [0],
            [0],
            [("long", [(0, 0)])],
        )


def test_transfer_converts_tq4_planes_through_the_chunk_staging():
    rows = 4
    spec = _tq4_spec(block_size=rows, tokens_per_state=1)
    source_bytes = rows * HEAD_DIM * 2
    source = torch.zeros(1, source_bytes, dtype=torch.uint8)
    destination = torch.zeros(1, rows, SLOT_BYTES, dtype=torch.uint8)
    converter = TQ4PullConverter.__new__(TQ4PullConverter)
    converter.local = {"long": (0, 0, 0)}
    converter.spec_of = {"long": spec}
    converter.tq4_names = {"long"}
    converter.enabled = True
    converter._logged = True
    converter.chunk = 2
    converter.staging = torch.empty(2 * converter.MAX_SOURCE_PLANE, dtype=torch.uint8)
    converter.staging_address = converter.staging.data_ptr()
    converter.kv_caches = {"long": (destination,)}
    converter.quantizer = SimpleNamespace(
        compress=lambda latent: torch.full((latent.shape[0], SLOT_BYTES), 5, dtype=torch.uint8)
    )
    engine = _CopyEngine()
    converted = converter.transfer(
        engine,
        "session",
        [source.data_ptr()],
        [{"long": (0, source_bytes)}],
        [source_bytes],
        [destination.data_ptr()],
        [destination.numel()],
        [("long", [(0, 0)])],
    )
    assert converted == 1
    assert engine.calls
    assert torch.all(destination == 5)