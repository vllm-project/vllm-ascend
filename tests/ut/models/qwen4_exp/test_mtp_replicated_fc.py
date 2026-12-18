# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch
from torch import nn
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear

from vllm_ascend.models.qwen4_exp import mtp


class _StubColumnParallelLinear(ColumnParallelLinear):
    """Lightweight ColumnParallelLinear stand-in that avoids distributed init."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        gather_output: bool = True,
        tp_size: int = 4,
        bias: bool = False,
        params_dtype: torch.dtype = torch.bfloat16,
        quant_config=None,
        prefix: str = "",
        return_bias: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.input_size = input_size
        self.output_size = output_size
        self.gather_output = gather_output
        self.tp_size = tp_size
        self.bias = nn.Parameter(torch.zeros(output_size, dtype=params_dtype)) if bias else None
        self.params_dtype = params_dtype
        self.quant_config = quant_config
        self.prefix = prefix
        self.return_bias = return_bias


def test_replace_mtp_entry_fc_replicates_under_tp(monkeypatch) -> None:
    created: list[tuple[int, int, dict]] = []

    class _FakeReplicatedLinear(ReplicatedLinear):
        def __init__(self, input_size: int, output_size: int, **kwargs) -> None:
            nn.Module.__init__(self)
            self.input_size = input_size
            self.output_size = output_size
            self.kwargs = kwargs
            created.append((input_size, output_size, kwargs))

    monkeypatch.setattr(mtp, "ReplicatedLinear", _FakeReplicatedLinear)

    predictor = nn.Module()
    predictor.fc_embedding = _StubColumnParallelLinear(
        2048, 2048, gather_output=True, tp_size=4, prefix="mtp.fc_embedding", return_bias=False
    )
    predictor.fc_hidden = _StubColumnParallelLinear(
        2048, 2048, gather_output=True, tp_size=4, prefix="mtp.fc_hidden", return_bias=False
    )

    mtp._replace_mtp_entry_fc_with_replicated(predictor)

    assert isinstance(predictor.fc_embedding, _FakeReplicatedLinear)
    assert isinstance(predictor.fc_hidden, _FakeReplicatedLinear)
    assert len(created) == 2
    assert created[0] == (
        2048,
        2048,
        {
            "bias": False,
            "params_dtype": torch.bfloat16,
            "quant_config": None,
            "prefix": "mtp.fc_embedding",
            "return_bias": False,
        },
    )
    assert created[1][2]["prefix"] == "mtp.fc_hidden"


def test_replace_mtp_entry_fc_skips_tp1_and_ungathered(monkeypatch) -> None:
    def _fail_replicated(*args, **kwargs):
        raise AssertionError("ReplicatedLinear should not be constructed for tp_size=1 or gather_output=False")

    monkeypatch.setattr(mtp, "ReplicatedLinear", _fail_replicated)

    predictor = nn.Module()
    emb = _StubColumnParallelLinear(2048, 2048, gather_output=True, tp_size=1, prefix="mtp.fc_embedding")
    hid = _StubColumnParallelLinear(2048, 2048, gather_output=False, tp_size=4, prefix="mtp.fc_hidden")
    predictor.fc_embedding = emb
    predictor.fc_hidden = hid

    mtp._replace_mtp_entry_fc_with_replicated(predictor)

    assert predictor.fc_embedding is emb
    assert predictor.fc_hidden is hid
