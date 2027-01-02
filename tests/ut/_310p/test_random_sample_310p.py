# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend._310p.worker.v2.sample import random_sample as sampler


class TestRandomSample(TestCase):
    def test_noise_is_ready_and_kept_alive_on_the_consumer_stream(self):
        # Real CPU sampling, with only the device and stream operations mocked.
        values = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        noise = torch.full_like(values, float("nan"))
        producer, consumer = object(), Mock()
        probs = Mock(shape=values.shape, dtype=values.dtype, device=SimpleNamespace(type="npu"))

        def check_noise_ready(_stream):
            # Each row has its own generator, so unwritten rows are still NaN at an early wait.
            self.assertFalse(noise.isnan().any().item(), "wait_stream called before all noise rows were populated")

        def divide(divisor):
            # Waiting after div_ would be too late, even if the wait was called.
            consumer.wait_stream.assert_called_with(producer)
            return values.div_(divisor)

        consumer.wait_stream.side_effect = check_noise_ready
        probs.div_.side_effect = divide
        generators = {i: torch.Generator().manual_seed(i) for i in range(len(values))}
        with (
            patch.object(sampler, "global_stream", return_value=producer),
            patch.object(sampler, "npu_stream_switch", return_value=nullcontext()),
            patch.object(torch.npu, "current_stream", return_value=consumer),
            patch.object(torch, "empty", return_value=noise),
            patch.object(noise, "record_stream") as record,
        ):
            sampled = sampler.random_sample(probs, generators)

        self.assertEqual(sampled.tolist(), [1, 2])
        # A wait orders production but doesn't tell the allocator about the consumer.
        record.assert_called_with(consumer)
