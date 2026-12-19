# SPDX-License-Identifier: Apache-2.0
import torch

from vllm_ascend.worker.v2.decision_graph import HeadReplay


def test_cpu_fallback():
    head = HeadReplay(lambda x: x + 1)
    with torch.inference_mode():
        assert head(torch.tensor(2)).item() == 3
    assert not head.entries and not head.hits


def test_kwargs_and_empty_args():
    head = HeadReplay(lambda value=1: value)
    with torch.inference_mode():
        assert head(value=3) == 3
        assert head() == 1
    assert not head.entries and not head.hits


def test_training_retains_gradients():
    head = HeadReplay(lambda x: x.square())
    x = torch.tensor(2.0, requires_grad=True)
    head(x).backward()
    assert x.grad.item() == 4
    assert not head.entries and not head.hits
