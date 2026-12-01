#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""Layout-dispatch contract of causal_conv1d_update_npu (gh#23084).

The upstream ``causal_conv1d_update`` wrapper assumes the mamba layout
(``conv_state`` as ``(lines, dim, state_len)`` and ``weight`` as
``(dim, width)``). GDN/KDA layers keep dim-last layouts, and the rebind in
patch_triton used to fail on import because no ``causal_conv1d_update_npu``
existed. These tests pin the shim contract: dim-last tensors are normalized
into mamba orientation as stride views with every kwarg preserved, mamba
tensors pass through untouched, and unknown layouts raise ``ValueError``.
"""

import importlib

import pytest
import torch

cc1d = importlib.import_module("vllm_ascend.ops.triton.mamba.causal_conv1d")

DIM, S, W, L, T, B = 64, 6, 4, 8, 12, 3


@pytest.fixture()
def upstream_calls(monkeypatch):
    calls = []

    def fake_upstream(
        x,
        conv_state,
        weight,
        bias=None,
        activation=None,
        conv_state_indices=None,
        num_accepted_tokens=None,
        query_start_loc=None,
        max_query_len=-1,
        null_block_id=None,
        validate_data=False,
        out=None,
    ):
        calls.append(
            {
                "x": x,
                "conv_state": conv_state,
                "weight": weight,
                "bias": bias,
                "activation": activation,
                "conv_state_indices": conv_state_indices,
                "num_accepted_tokens": num_accepted_tokens,
                "query_start_loc": query_start_loc,
                "max_query_len": max_query_len,
                "null_block_id": null_block_id,
                "validate_data": validate_data,
                "out": out,
            }
        )
        return x

    monkeypatch.setattr(cc1d, "causal_conv1d_update", fake_upstream)
    return calls


def test_dim_last_layout_is_normalized_into_mamba_views(upstream_calls):
    weight = torch.randn(W, DIM)
    conv_state = torch.randn(L, S, DIM)
    x = torch.randn(T, DIM)
    indices = torch.arange(B, dtype=torch.int32)
    accepted = torch.full((B,), 2, dtype=torch.int32)
    qsl = torch.arange(0, T + 1, T // B, dtype=torch.int32)
    out = torch.empty_like(x)

    ret = cc1d.causal_conv1d_update_npu(
        x,
        conv_state,
        weight,
        None,
        None,
        indices,
        accepted,
        qsl,
        T // B,
        out=out,
    )

    assert len(upstream_calls) == 1
    call = upstream_calls[0]
    # The shim must normalize without copies: transposed stride views.
    assert call["weight"].data_ptr() == weight.data_ptr()
    assert tuple(call["weight"].shape) == (DIM, W)
    assert tuple(call["weight"].stride()) == (1, DIM)
    assert call["conv_state"].data_ptr() == conv_state.data_ptr()
    assert tuple(call["conv_state"].shape) == (L, DIM, S)
    assert tuple(call["conv_state"].stride()) == (S * DIM, 1, DIM)
    # Every spec/varlen kwarg must be forwarded untouched.
    assert call["conv_state_indices"] is indices
    assert call["num_accepted_tokens"] is accepted
    assert call["query_start_loc"] is qsl
    assert call["max_query_len"] == T // B
    assert call["out"] is out
    assert ret is x


def test_mamba_layout_passes_through_untouched(upstream_calls):
    weight = torch.randn(DIM, W)
    conv_state = torch.randn(L, DIM, S)
    x = torch.randn(T, DIM)

    cc1d.causal_conv1d_update_npu(x, conv_state, weight)

    call = upstream_calls[0]
    assert call["weight"] is weight
    assert call["conv_state"] is conv_state
    assert call["x"] is x


def test_3d_x_resolves_feature_dim(upstream_calls):
    weight = torch.randn(W, DIM)
    conv_state = torch.randn(L, S, DIM)
    x = torch.randn(B, DIM, 1)

    cc1d.causal_conv1d_update_npu(x, conv_state, weight)

    call = upstream_calls[0]
    assert tuple(call["weight"].shape) == (DIM, W)
    assert tuple(call["conv_state"].shape) == (L, DIM, S)


def test_unknown_layouts_raise_value_error():
    x = torch.randn(T, DIM)
    with pytest.raises(ValueError, match="Unsupported causal_conv1d_update layout"):
        cc1d.causal_conv1d_update_npu(x, torch.randn(4, 4, 4), torch.randn(3, 3))
    # width == dim is ambiguous and must not silently pick a layout.
    with pytest.raises(ValueError, match="Unsupported causal_conv1d_update layout"):
        cc1d.causal_conv1d_update_npu(x, torch.randn(L, 2, DIM), torch.randn(DIM, DIM))
    with pytest.raises(ValueError, match="2D weights and 3D states"):
        cc1d.causal_conv1d_update_npu(x, torch.randn(L, DIM, S), torch.randn(2, 2, 2))
    with pytest.raises(ValueError, match="2D/3D inputs"):
        cc1d.causal_conv1d_update_npu(x.unsqueeze(0).unsqueeze(0), torch.randn(L, DIM, S), torch.randn(W, DIM))
