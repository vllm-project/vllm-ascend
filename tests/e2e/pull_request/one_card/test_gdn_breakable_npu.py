# SPDX-License-Identifier: Apache-2.0
"""Check that replay uses current GDN rows and updates both state tensors."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn
from vllm.compilation import breakable_cudagraph
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context

from vllm_ascend.attention import gdn as g
from vllm_ascend.attention import gdn_attn_builder as builder
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.ops.layernorm import AscendRMSNormGated
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import weak_ref_tensor

H, D, T = 4, 128, 4
W = H * D
DT = torch.bfloat16
DEVICE = torch.device("npu")
KEY = "layers.0.linear_attn"


def sample(shape, seed, scale=0.2):
    src = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    return (src * scale).to(device=DEVICE, dtype=DT)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix = KEY
        self.tp_size = 1
        self.num_k_heads = self.num_v_heads = H
        self.head_k_dim = self.head_v_dim = D
        self.key_dim = self.value_dim = W
        self.activation = "silu"
        self.model_config = NS(dtype=DT)
        self.conv1d = nn.Conv1d(1, 3 * W, 4, bias=False, device=DEVICE, dtype=DT)
        self.conv1d.weight.copy_(sample((3 * W, 1, 4), 7))
        self.norm = AscendRMSNormGated(D, norm_before_gate=True, device=DEVICE, dtype=DT)
        self.dt_bias = torch.zeros(H, dtype=torch.float32, device=DEVICE)
        self.A_log = torch.zeros_like(self.dt_bias)
        g.initialize_packed_conv_weight(self)
        g._pack_conv_weights(self.conv1d)
        g._refresh_recurrent_gate_bias(self)
        self.kv_cache = (sample((12, 3, 3 * W), 8), sample((12, H, D, D), 9, 0.01))

    def _forward_core(self, *args, **kwargs):
        return g.AscendGatedDeltaNetAttention._forward_core(self, *args, **kwargs)


def decode(rows):
    ids = torch.tensor(rows, dtype=torch.int32, device=DEVICE)
    cu = torch.arange(T + 1, dtype=torch.int32, device=DEVICE)
    meta = g.GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=T,
        num_decode_tokens=T,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=T,
        non_spec_state_indices_tensor=ids,
    )
    meta.non_spec_query_start_loc = cu
    meta.non_spec_decode_metadata = builder.GDNDecodeMetadata(
        causal_conv1d=builder.GDNCausalConv1dMetadata(query_start_loc=cu, cache_indices=ids, initial_state_mode=None),
        actual_seq_lengths=builder._build_actual_seq_lengths(cu, T),
    )
    return meta


@torch.no_grad()
def test_packed_gdn_breakable_replay():
    init_device_properties_triton()
    with (
        set_current_vllm_config(VllmConfig()),
        torch.npu.stream(torch.npu.Stream()),
        patch.object(torch.cuda, "CUDAGraph", UpdatableGraph),
        patch.object(breakable_cudagraph, "weak_ref_tensor", weak_ref_tensor),
        patch.object(g, "get_pcp_group", return_value=NS(world_size=1)),
    ):
        layer = Layer()
        initial = [s.clone() for s in layer.kv_cache]
        x, ba = sample((T, 4 * W), 17), sample((T, 2 * H), 18)
        a, b = decode([1, 2, 3, 4]), decode([4, 3, 2, 1])
        ctx = ForwardContext(
            no_compile_layers={KEY: layer},
            attn_metadata={KEY: a},
            slot_mapping={},
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        )

        def forward():
            mixed = x * 0.5
            out = torch.empty((T, H, D), device=DEVICE, dtype=DT)
            torch.ops.vllm.qwen_gdn_packed_attention_core_norm_with_output(mixed, ba, out, KEY, False)
            return out * 2

        def run(fn):
            snapshots = []
            for step, metadata in enumerate((a, b, b)):
                # Reset for a single-variable row swap, then carry state across one step.
                if step < 2:
                    for target, source in zip(layer.kv_cache, initial):
                        target.copy_(source)
                ctx.attn_metadata = {KEY: metadata}
                result = fn()
                snapshots.append(tuple(t.cpu().clone() for t in (result, *layer.kv_cache)))
            return snapshots

        with override_forward_context(ctx):
            refs = run(forward)
            assert not torch.equal(refs[0][0], refs[1][0])
            assert not torch.equal(refs[1][0], refs[2][0])
            ctx.attn_metadata = {KEY: a}
            capture = breakable_cudagraph.BreakableCUDAGraphCapture()
            torch.npu.synchronize()
            with capture:
                output = forward()
            assert capture.num_graphs == 2 and capture.num_eager_breaks == 1

            def replay():
                capture.replay()
                return output

            for actual, reference in zip(run(replay), refs):
                for value, expected in zip(actual, reference):
                    assert torch.isfinite(value).all()
                    torch.testing.assert_close(value, expected, atol=0, rtol=0)
