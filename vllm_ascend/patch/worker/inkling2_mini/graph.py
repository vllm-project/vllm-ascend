# SPDX-License-Identifier: Apache-2.0
"""Use Ascend breakable ACL graphs around dynamic attention and conv state."""

import torch
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphCapture,
    eager_break_during_capture,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


def capturing():
    capture = BreakableCUDAGraphCapture.current()
    return capture is not None and capture._capturing


def install():
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention
    from vllm.models.inkling2.nvidia.sconv import Inkling2ShortConv

    from .eager import reuse_host_metadata

    forward = Inkling2ShortConv.forward
    mix = Inkling2ShortConv.conv_mix
    replay = BreakableCUDAGraphCapture.replay

    @reuse_host_metadata
    def replay_with_metadata(self):
        replay(self)
        if not getattr(self, "_inkling2_replay_logged", False):
            self._inkling2_replay_logged = True
            logger.info(
                "Inkling 2 Mini ACL graph replay: %d captured segments, %d eager breaks",
                self.num_graphs,
                self.num_eager_breaks,
            )

    BreakableCUDAGraphCapture.replay = replay_with_metadata

    @eager_break_during_capture
    def conv_into(self, x, positions, addend, residual, out, owner):
        forward(self, x, positions, addend, residual, out, owner)

    def conv(self, x, positions, addend=None, residual=None, out=None, owner=None):
        if not capturing():
            return forward(self, x, positions, addend, residual, out, owner)
        if out is None:
            out = torch.empty_like(x if addend is None else addend)
        conv_into(self, x, positions, addend, residual, out, owner)
        return out

    @eager_break_during_capture
    def mix_into(
        self,
        x,
        positions,
        out,
        stack,
        last,
        queries,
        norm,
        addend,
        residual,
        sp,
        halo,
        prefix_align,
        owner,
        destination,
    ):
        destination.copy_(
            mix(self, x, positions, out, stack, last, queries, norm, addend, residual, sp, halo, prefix_align, owner)
        )

    def conv_mix(
        self,
        x,
        positions,
        out,
        stack,
        last,
        queries,
        norm,
        addend=None,
        residual=None,
        sp=None,
        halo=0,
        prefix_align=0,
        owner=None,
    ):
        if not capturing():
            return mix(
                self, x, positions, out, stack, last, queries, norm, addend, residual, sp, halo, prefix_align, owner
            )
        assert sp is None
        destination = out.new_empty((queries.shape[0], *out.shape), dtype=torch.float32 if norm is None else out.dtype)
        mix_into(
            self,
            x,
            positions,
            out,
            stack,
            last,
            queries,
            norm,
            addend,
            residual,
            sp,
            halo,
            prefix_align,
            owner,
            destination,
        )
        return destination

    Inkling2Attention._attention = eager_break_during_capture(Inkling2Attention._attention)
    Inkling2ShortConv.forward = conv
    Inkling2ShortConv.conv_mix = conv_mix
