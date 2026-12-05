# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm_ascend.core.hybrid_cache_recovery import resolve_hybrid_cache_prefix, uses_decode_bench_history


@pytest.mark.parametrize(
    "name,children,expected",
    [
        (None, [], False),
        ("DecodeBenchConnector", [], True),
        ("NixlConnector", [], False),
        ("MultiConnector", [], False),
        ("MultiConnector", ["NixlConnector"], False),
        ("MultiConnector", ["DecodeBenchConnector", "NixlConnector"], True),
    ],
)
def test_real_connectors_keep_their_existing_lookup(name, children, expected):
    transfer = (
        None
        if name is None
        else SimpleNamespace(
            kv_connector=name,
            kv_connector_extra_config={"connectors": [{"kv_connector": child} for child in children]},
        )
    )
    assert uses_decode_bench_history(transfer) is expected


@pytest.mark.parametrize(
    "required,states,alignment,limit,window,expected",
    [
        ([8192], {1: 8192, 2: 0}, 1024, 8192, 2048, (6144, (1, 2))),
        ([8192], {1: 6144, 2: 0}, 1024, 8192, 2048, (6144, (2,))),
        ([4096, 2048], {1: 8192}, 1024, 8192, 0, (2048, (1,))),
        ([131071], {1: 131072}, 12288, 131071, 0, (122880, (1,))),
        ([1024], {1: 1024, 2: 0}, 128, 1024, 2048, (0, (1,))),
        ([0], {1: 0}, 128, 1024, 0, (0, ())),
        ([8192], {1: 4096}, 128, 4096, 0, (4096, ())),
    ],
)
def test_recovery_matches_exact_state_boundary_and_covers_external_window(
    required, states, alignment, limit, window, expected
):
    before = states.copy()
    assert (
        resolve_hybrid_cache_prefix(
            required,
            states,
            alignment=alignment,
            max_cache_hit_length=limit,
            external_window=window,
        )
        == expected
    )
    assert states == before


@pytest.mark.parametrize(
    "required,states,alignment,limit,window",
    [
        ([], {}, 128, 1024, 0),
        ([1024], {}, 0, 1024, 0),
        ([1024], {}, 128, -1, 0),
        ([1024], {}, 128, 1024, -1),
        ([-1], {}, 128, 1024, 0),
        ([1024], {1: -1}, 128, 1024, 0),
    ],
)
def test_invalid_recovery_geometry_is_rejected(required, states, alignment, limit, window):
    with pytest.raises(ValueError):
        resolve_hybrid_cache_prefix(
            required, states, alignment=alignment, max_cache_hit_length=limit, external_window=window
        )
