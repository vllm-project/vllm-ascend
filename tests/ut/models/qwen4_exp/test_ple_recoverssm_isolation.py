# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadataBuilder

from vllm_ascend.models.qwen4_exp.ple import AscendPLEMetadataBuilder


@pytest.mark.parametrize(("recover", "kda"), [(False, False), (True, False), (True, True)])
def test_ple_isolates_recovery_flags_without_mutating_target(monkeypatch, recover, kda):
    target = NS(cache_config=NS(use_replayssm=recover, use_kda_recoverssm=kda, block_size=1024))
    received = []

    def initialize(self, spec, names, config, device):
        received.append(config.cache_config)

    monkeypatch.setattr(PleShortConvAttentionMetadataBuilder, "__init__", initialize)
    AscendPLEMetadataBuilder(object(), ["model.layers.2.ple"], target, torch.device("cpu"))
    (ple,) = received
    assert (ple.use_replayssm, ple.use_kda_recoverssm, ple.block_size) == (False, False, 1024)
    assert (target.cache_config.use_replayssm, target.cache_config.use_kda_recoverssm) == (recover, kda)
