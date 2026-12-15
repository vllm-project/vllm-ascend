# SPDX-License-Identifier: Apache-2.0
"""Bind Ascend implementations to the upstream Inkling 2 Mini worker."""

from contextlib import ExitStack, contextmanager
from functools import cache, partial
from unittest.mock import patch


@cache
def _install():
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadataBuilder
    from vllm.models.inkling2.nvidia import attention, loop, model, moe, sconv, vision
    from vllm.models.inkling2.nvidia.ops import conv_mix

    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.models.inkling2_mini import eager, grouped
    from vllm_ascend.models.inkling2_mini import vision as vision_ops

    attention.Inkling2Attention._attention = eager.attention
    attention.Inkling2Attention.process_weights_after_loading = lambda self: None
    attention.Inkling2AttentionBackend.get_builder_cls = staticmethod(lambda: eager.MetadataBuilder)
    attention.linear = eager.linear
    attention.use_qkv_bmm = lambda *args: False
    InklingSconvMetadataBuilder.build = eager.conv_metadata_build
    model.rms_norm = eager.rms
    model.compute_log_scaling_tau = lambda pos, n, alpha: 1 + ((pos.float() + 1) / n).clamp_min(1).log() * alpha
    for module in (model, conv_mix, loop):
        module.attn_res = eager.attn_res
    sconv.fused_conv_mix = partial(eager.conv_mix_with_int64, conv_mix.conv_mix)
    sconv.linear_k_groups = eager.linear_groups
    loop.Inkling2LoopDecoderLayer.blend = eager.loop_blend
    loop.Inkling2LoopModel.forward = eager.reuse_host_metadata(loop.Inkling2LoopModel.forward)
    moe.Inkling2Experts.process_weights_after_loading = grouped.prepare
    moe.Inkling2MoE.forward = grouped.forward
    _install_graph_breaks()
    short_conv = DeviceOperator.get_inkling2_short_conv()(eager.short_conv)
    sconv.short_conv = conv_mix.short_conv = eager.short_conv = short_conv
    vision.gather_patches = vision_ops.gather_patches
    vision.embed_tokens = vision_ops.embed_tokens
    vision.scaled_residual_norm_ = vision_ops.residual_norm


@cache
def _install_draft():
    import torch
    import torch.nn.functional as F
    from vllm.models.inkling2.nvidia import dspark

    from vllm_ascend.models.inkling2_mini import draft, eager

    dspark._RMSNorm.forward = draft.draft_norm
    dspark.linear = eager.linear
    dspark.rope_ = draft.rope
    dspark.qk_norm_rope_ = draft.qk_norm_rope
    dspark.mix_rmsnorm = lambda targets, alpha, weight, eps: eager.rms(
        (targets.float() * alpha[None, :, None]).sum(1), weight, eps, targets.dtype
    )
    dspark.silu_and_mul = lambda x: (F.silu(x.float().chunk(2, -1)[0]) * x.float().chunk(2, -1)[1]).to(x.dtype)
    dspark.add_softcap = lambda a, b, limit: (
        limit * (((a.float() + b.float()).to(a.dtype).float()) / limit).tanh()
    ).to(a.dtype)
    dspark.greedy_argmax = lambda x: torch.nan_to_num(x, nan=-torch.inf).argmax(dim=-1)
    dspark.Inkling2DraftSelfAttention._write_kv = draft.write_draft_cache
    dspark.Inkling2DraftSelfAttention.forward = draft.draft_attention
    dspark.Inkling2MarkovHead.fold = draft.markov_fold
    dspark.Inkling2MarkovHead.context = draft.markov_context
    dspark.Inkling2MarkovHead.step = draft.markov_step


def _install_graph_breaks():
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, eager_break_during_capture
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention
    from vllm.models.inkling2.nvidia.sconv import Inkling2ShortConv

    forward = Inkling2ShortConv.forward
    mix = Inkling2ShortConv.conv_mix

    def capturing():
        capture = BreakableCUDAGraphCapture.current()
        return capture is not None and capture._capturing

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


def _vision_attention_patch():
    from vllm.models.inkling2.nvidia import vision

    from vllm_ascend.models.inkling2_mini.vision import vision_attention
    from vllm_ascend.ops.mm_encoder_attention import AscendMMEncoderAttention

    class AscendInkling2VisionAttention(vision.Inkling2VisionAttention):
        def __init__(self, width, num_heads):
            super().__init__(width, num_heads)
            self.mm_attention = AscendMMEncoderAttention(num_heads, self.head_dim)

        forward = vision_attention

    return patch.object(vision, "Inkling2VisionAttention", AscendInkling2VisionAttention)


@contextmanager
def model_load_scope(*, with_dspark=False):
    """Install worker overrides and scope constructor substitutions to loading."""
    _install()
    with ExitStack() as stack:
        stack.enter_context(_vision_attention_patch())
        if with_dspark:
            from vllm.models.inkling2.nvidia import dspark

            from vllm_ascend.models.inkling2_mini.draft import DraftCacheBackend

            _install_draft()
            stack.enter_context(patch.object(dspark, "FlashAttentionBackend", DraftCacheBackend))
        yield
