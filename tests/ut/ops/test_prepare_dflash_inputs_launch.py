#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

"""Launcher-level unit tests for the DFlash input kernel warmup integration.

``prepare_dflash_inputs`` passes ``BLOCK_SIZE`` to the Triton kernel as a
``tl.constexpr`` whose reachable value set is exactly
``_CONTEXT_TILE_WIDTHS`` (8 power-of-two buckets). The warmup wrapper
``PrepareDFlashInputsKernel`` precompiles every bucket at startup so no
width is compiled for the first time during serving (see #20334). These
tests pin down four properties:

  1. The launcher always derives a tile width within the enumerated bucket set.
  2. Every runtime combination dispatches to a key that ``get_warmup_keys``
     produces (the "dispatch falls inside the warmup domain" property).
  3. Each worker's context partition still fits inside its single masked tile.
  4. The warmup key domain is a finite, small set.

No NPU hardware required: only pure-arithmetic helpers and the wrapper's
key enumeration are exercised.
"""

import pytest

from vllm_ascend.ops.triton.spec_decode.prepare_dflash_inputs import (
    _CONTEXT_TILE_WIDTHS,
    _context_tile_width,
    _workers_per_req,
)

try:
    from vllm_ascend.ops.triton.spec_decode.prepare_dflash_inputs import (
        PrepareDFlashInputsKernel,
    )

    _HAS_WRAPPER = True
except ImportError:
    _HAS_WRAPPER = False

# ──────────────────────────────────────────────────────────────────────────────
# Pure arithmetic: tile width + workers derivation
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "max_len,workers,expected",
    [
        (1, 48, 2),
        (2, 48, 2),
        (65, 48, 2),
        (129, 48, 4),
        (193, 48, 8),
        (385, 48, 16),
        (769, 48, 32),
        (1537, 48, 64),
        (3073, 48, 128),
        (6145, 48, 256),
        (8192, 48, 256),
        (2, 1, 2),
        (3, 1, 4),
        (255, 1, 256),
        (256, 256, 2),
    ],
)
def test_context_tile_width_known_values(max_len, workers, expected):
    """The tile width formula produces the expected power-of-two value."""
    assert _context_tile_width(max_len, workers) == expected


@pytest.mark.parametrize(
    "max_len",
    [
        1,
        2,
        3,
        5,
        9,
        17,
        33,
        65,
        129,
        193,
        257,
        385,
        513,
        769,
        1025,
        1537,
        2049,
        3073,
        4097,
        6145,
        8192,
    ],
)
@pytest.mark.parametrize("vectorcores", [4, 8, 16, 48, 64])
def test_tile_width_always_in_bucket_set(max_len, vectorcores):
    """Every launcher-computed width is in _CONTEXT_TILE_WIDTHS (closed domain)."""
    workers = _workers_per_req(1, vectorcores, max_len, 9, 8)
    width = _context_tile_width(max_len, workers)
    assert width in _CONTEXT_TILE_WIDTHS, (
        f"L={max_len} vc={vectorcores} workers={workers} produced width {width} outside bucket set"
    )


@pytest.mark.parametrize(
    "max_len",
    [
        1,
        9,
        65,
        129,
        385,
        1025,
        3073,
        8192,
        3,
        17,
        29,
        61,
    ],
)
@pytest.mark.parametrize("vectorcores", [4, 48, 64])
def test_context_partition_fits_in_single_tile(max_len, vectorcores):
    """workers_per_req * BLOCK_SIZE must cover max_target_query_len."""
    workers = _workers_per_req(1, vectorcores, max_len, 9, 8)
    width = _context_tile_width(max_len, workers)
    assert workers * width >= max_len, (
        f"partition {max_len} over {workers} workers with width {width} would drop the tail"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Wrapper: dispatch → warmup key domain closure
# ──────────────────────────────────────────────────────────────────────────────

_CONFIG = dict(
    block_size=128,
    block_stride=128,
    cp_size=1,
    cp_interleave=1,
    parallel_drafting_token_id=151669,
    num_query_per_req=9,
    num_speculative_steps=8,
    max_num_reqs=64,
    max_num_tokens=8192,
    max_model_len=16384,
    cp_ranks=range(1),
)


@pytest.mark.skipif(not _HAS_WRAPPER, reason="wrapper requires vllm warmup framework")
class TestWarmupKeyDomain:
    """Dispatch must fall inside get_warmup_keys for every runtime combination."""

    def _warmup_keys(self):
        kernel = PrepareDFlashInputsKernel()
        return set(kernel.get_warmup_keys(**_CONFIG))

    @pytest.mark.parametrize(
        "max_len",
        [
            1,
            2,
            3,
            9,
            65,
            129,
            193,
            385,
            769,
            1025,
            1537,
            2049,
            3073,
            6145,
            8192,
        ],
    )
    @pytest.mark.parametrize("vectorcores", [4, 48, 64])
    @pytest.mark.parametrize("sample_from_anchor", [False, True])
    def test_dispatch_falls_inside_warmup_domain(self, max_len, vectorcores, sample_from_anchor):
        """The key produced by the runtime dispatch must be pre-compiled
        for both sample_from_anchor variants."""
        kernel = PrepareDFlashInputsKernel()
        workers = _workers_per_req(1, vectorcores, max_len, 9, 8)
        width = _context_tile_width(max_len, workers)
        runtime_key = kernel.dispatch(
            block_size=128,
            block_stride=128,
            cp_rank=0,
            cp_size=1,
            cp_interleave=1,
            parallel_drafting_token_id=151669,
            num_query_per_req=9,
            num_speculative_steps=8,
            max_num_reqs=64,
            max_num_tokens=8192,
            max_model_len=16384,
            sample_from_anchor=sample_from_anchor,
            block_size_kernel=width,
        )
        assert runtime_key in self._warmup_keys(), (
            f"runtime key for L={max_len} vc={vectorcores} width={width} "
            f"anchor={sample_from_anchor} not in warmup domain"
        )

    def test_warmup_domain_covers_all_8_buckets_both_anchors(self):
        """get_warmup_keys must produce keys for all 8 tile-width buckets
        under both sample_from_anchor variants."""
        keys = self._warmup_keys()
        for anchor in (False, True):
            widths = {k.block_size_kernel for k in keys if k.sample_from_anchor == anchor}
            assert widths == set(_CONTEXT_TILE_WIDTHS), (
                f"anchor={anchor}: missing widths {set(_CONTEXT_TILE_WIDTHS) - widths}"
            )

    def test_warmup_domain_is_finite_and_small(self):
        """The total key count must be small (startup-feasible)."""
        keys = self._warmup_keys()
        assert len(keys) <= 16, (
            f"key domain has {len(keys)} keys; expected <= 16 "
            f"(8 buckets × 2 anchor variants × 1 scalar-specialization class)"
        )
