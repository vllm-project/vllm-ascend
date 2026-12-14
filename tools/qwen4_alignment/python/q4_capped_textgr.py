"""Shape-polymorphic inference registration for the bounded-row native CANN op."""

from typing import Optional

import torch


@torch.library.custom_op("q4_a5::textgr_capped", mutates_args=(), device_types="npu")
def textgr_capped(
    x: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gate: Optional[torch.Tensor],
    gamma: torch.Tensor,
    channels: int,
    eps: float,
    cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    def evaluate(rows):
        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            rows.unsqueeze(0),
            down,
            up,
            w_gate=gate,
            channels=channels,
            gamma=gamma,
            eps=eps,
            need_backward=False,
        )
        return outputs[0].squeeze(0), outputs[1].squeeze(0) if gate is not None else x.new_empty(
            (0,)
        )

    if x.shape[0] == 0:
        return _shapes(x, down, up, gate, gamma, channels, eps, cap)
    from q4_prompt_textgr import execute, plan, scheduled_rows

    layout = plan(scheduled_rows.get(), x.shape[0])
    if not layout and x.shape[0] <= cap:
        return evaluate(x)
    rows = x.contiguous().unsqueeze(0)
    if layout:
        mixed, inject, *_ = execute(rows, down, up, gate, gamma, channels, eps, False, layout)
    else:
        from q4_textgr_chunks import forward

        mixed, inject, *_ = forward(rows, down, up, gate, gamma, channels, eps, False)
    return mixed[0], inject[0] if gate is not None else x.new_empty((0,))


@textgr_capped.register_fake
def _shapes(x, down, up, gate, gamma, channels, eps, cap):
    return x.new_empty((x.shape[0], x.shape[1] // channels)), (
        x.new_empty((x.shape[0], channels)) if gate is not None else x.new_empty((0,))
    )
