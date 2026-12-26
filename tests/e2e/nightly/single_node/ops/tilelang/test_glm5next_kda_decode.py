# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.glm5next import kda
from vllm_ascend.ops.kda_recoverssm import KDARecoverSSMCommitContext
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.kda import verify
from vllm_ascend.ops.triton.kda import recoverssm

pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")


def test_glm_kda_verify_and_commit_accepted_prefix(monkeypatch):
    # The upstream record allocator imports FLA, which can initialize a device.
    torch.npu.set_device(0)
    from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords

    device = torch.device("npu", 0)
    workspace = WorkspaceManager(device)
    monkeypatch.setattr(verify, "current_workspace_manager", lambda: workspace)
    generator = torch.Generator().manual_seed(42)
    heads, dim, window = 16, 128, 3
    channels = 3 * heads * dim

    def sample(*shape):
        return (torch.randint(-4, 5, shape, generator=generator) / 8).bfloat16()

    history = sample(3, window + 2, channels)
    state = sample(3, heads, dim, dim).float() / 8
    conv, checkpoint = history.to(device), state.to(device)
    weight = sample(4, channels)
    norm_weight = sample(dim)
    norm = SimpleNamespace(weight=norm_weight.to(device), eps=1e-5, activation="sigmoid", bias=None)
    layer = SimpleNamespace(
        kv_cache=(conv.transpose(1, 2) if is_conv_state_dim_first() else conv, checkpoint),
        recoverssm_records=AscendKDARecords.allocate(
            1, heads, window, dim, torch.bfloat16, device, verify_dtype=torch.float32
        ),
        gate_lower_bound=-5.0,
        kda_lower_bound=-5.0,
        A_log=torch.zeros(heads, dtype=torch.float32, device=device),
        dt_bias=torch.zeros(heads * dim, dtype=torch.float32, device=device),
        _merged_conv_weight=weight.to(device),
        o_norm=norm,
    )
    kda.prepare_kda_verify([layer])
    registry = JitWarmupRegistry(None)
    with registry.activate():
        kda.register_kda_verify({"glm": layer})
    registry.warmup()
    context = KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=window, max_num_reqs=1, tilelang_commit=layer.kda_verify.commit
    )
    fallback = Mock(side_effect=AssertionError("unexpected Triton state update"))
    monkeypatch.setattr(recoverssm, "commit_kda_state", fallback)

    indices = torch.tensor([1], dtype=torch.int32, device=device)
    for length, accepted in ((window, 2), (1, 1)):
        packed = sample(length, channels + heads)
        x, beta = packed.split((channels, heads), dim=1)
        forget, gate = sample(length, heads, dim) - 2, sample(length, heads, dim)
        starts = torch.tensor([0, length], dtype=torch.int32, device=device)
        out = torch.empty((1, length, heads, dim), dtype=torch.bfloat16, device=device)
        x_npu, beta_npu = packed.to(device).split((channels, heads), dim=1)
        before = checkpoint.clone()
        assert verify.try_glm_conv_verify(
            layer.kda_verify,
            x_npu,
            forget[None].to(device),
            beta_npu[None],
            gate.to(device),
            conv,
            checkpoint,
            starts,
            indices,
            out,
        )
        assert torch.equal(checkpoint, before)
        context.commit(torch.tensor([accepted], dtype=torch.int32, device=device), indices, starts)

        # The rejected suffix contributes to Verify output but never to the next call's history or checkpoint.
        raw = torch.cat((history[1, :3], x))
        filtered = (raw.unfold(0, 4, 1).float() * weight.T.float()).sum(-1)
        q, k, v = F.silu(filtered).bfloat16().float().view(length, 3, heads, dim).unbind(1)
        q, k = F.normalize(q, dim=-1) / dim**0.5, F.normalize(k, dim=-1)
        expected = []
        current = state[1]
        for t in range(length):
            current = current * (layer.kda_lower_bound * forget[t].float().sigmoid()).exp()[:, None, :]
            correction = beta[t].float().sigmoid()[:, None] * (v[t] - (current @ k[t, :, :, None]).squeeze(-1))
            current = current + correction[:, :, None] * k[t, :, None, :]
            expected.append((current @ q[t, :, :, None]).squeeze(-1))
            if t + 1 == accepted:
                state[1].copy_(current)
        core = torch.stack(expected).bfloat16().float()
        normalized = F.rms_norm(core, (dim,), norm_weight.float(), norm.eps)
        expected_out = (normalized * gate.float().sigmoid()).bfloat16()
        torch.testing.assert_close(out[0].cpu(), expected_out, rtol=2**-6, atol=2**-6)
        torch.testing.assert_close(checkpoint[1].cpu(), state[1], rtol=2**-10, atol=2**-16)
        history[1, :3].copy_(raw[accepted : accepted + 3])
        assert torch.equal(conv[1, :3].cpu(), history[1, :3])
        assert torch.equal(conv.cpu()[[0, 2]], history[[0, 2]])
        assert torch.equal(checkpoint.cpu()[[0, 2]], state[[0, 2]])
