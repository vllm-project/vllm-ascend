# SPDX-License-Identifier: Apache-2.0
"""BF16 GLM5Next verification with native projections and a fused TileLang middle."""

from functools import lru_cache
from types import SimpleNamespace

import tilelang
import torch
import torch.nn.functional as F

from .kda_gate import GATE_TILE_ROWS, gate_projection_program
from .kda_recurrent import small_batch_program


def gate_schedule(board, batch, tokens):
    """Select the gate and vector schedules measured on Atlas 850E and 850."""
    dt_board = board == "Ascend950DT_9581"
    pr_board = board == "Ascend950PR_958b"
    if tokens == 6:
        return batch >= 5, False
    if tokens == 8:
        batch_gates = batch >= 5 and (dt_board or (pr_board and batch in (9, 10)))
        return batch_gates, batch_gates or (pr_board and batch >= 11)
    if dt_board or pr_board:
        return tokens > 8 or batch >= (5 if dt_board else 3) or (tokens == 5 and batch == 4), True
    return False, False


def projection_rows(board, batch, tokens):
    """Use the padded native GEMM shapes from the tuned benchmark."""
    rows = batch * tokens
    if tokens in (6, 8) and batch in (6, 7, 8):
        return max(rows, 54), rows
    if tokens == 6 and batch in (14, 17, 19, 22):
        return rows + tokens, rows
    if board == "Ascend950DT_9581" and (tokens, batch) == (5, 20):
        return 105, 100
    if board == "Ascend950DT_9581" and (tokens, batch) == (13, 10):
        return 143, 160
    return rows, rows


@lru_cache(maxsize=1)
def compile_gate():
    config = SimpleNamespace(heads=64, dim=128)
    return tilelang.compile(gate_projection_program(config), target="ascend", execution_backend="cython")


def compile_middle(eps, lower_bound, page_layout, batch, tokens, batch_gates, fast_math):
    reuse_weights = batch in (1, 3, 5, 6, 7, 8, 9, 10)
    precompute_keys = (
        fast_math and -5 <= lower_bound <= 0 and ((tokens == 9 and batch >= 11) or (tokens == 16 and batch >= 32))
    )
    # B is dynamic. The middle schedule only specializes one- and two-request batches.
    return _compile_middle(
        eps, lower_bound, page_layout, min(batch, 3), tokens, batch_gates, fast_math, reuse_weights, precompute_keys
    )


@lru_cache(maxsize=256)
def _compile_middle(
    eps, lower_bound, page_layout, batch, tokens, batch_gates, fast_math, reuse_weights, precompute_keys
):
    config = SimpleNamespace(
        batch=batch, tokens=tokens, hidden=4096, heads=64, dim=128, eps=eps, lower_bound=lower_bound
    )
    program = small_batch_program(
        config,
        reuse_weights=reuse_weights,
        batch_gates=batch_gates,
        fast_math=fast_math,
        precompute_keys=precompute_keys,
        page_layout=page_layout,
    )
    return tilelang.compile(program, target="ascend", execution_backend="cython")


class FusedMiddle:
    """Bind one layer's native GEMM weights and paged ReplaySSM caches.

    Call with uniform verification lengths and metadata rows containing convolution
    page IDs, checkpoint page IDs and accepted lengths, respectively.
    """

    def __init__(self, layer, batch=None):
        import torch_npu

        batch_records = len(layer.kv_cache) == 2
        decay = normalized_key = None
        if batch_records:
            conv, state = layer.kv_cache
            records = layer.recoverssm_records
            if records is None:
                raise ValueError("FusedMiddle requires bound RecoverSSM records")
            corr, kg = records.correction, records.key_gate
            decay, normalized_key = records.decay_cache, records.normalized_key_cache
        else:
            conv, state, corr, kg = layer.kv_cache
        if layer._conv_state_dim_first:
            conv = conv.transpose(-1, -2)
        if layer.kda_lower_bound is None:
            raise ValueError("FusedMiddle requires a bounded KDA decay gate")
        if (
            conv.ndim != 3
            or conv.shape[2] != 3 * 64 * 128
            or state.shape[1:] != (64, 128, 128)
            or corr.ndim != 4
            or corr.shape[1] != 64
            or corr.shape[3] != 128
            or kg.ndim != 4
            or kg.shape[1] != 64
            or kg.shape[3] != 256
            or conv.stride(2) != 1
            or any(not t[0].is_contiguous() for t in (state, corr, kg))
            or conv.dtype != torch.bfloat16
            or state.dtype != torch.float32
            or corr.dtype != torch.float32
            or kg.dtype != torch.bfloat16
            or any(t.device != conv.device for t in (state, corr, kg))
        ):
            raise ValueError("Unsupported ReplaySSM page layout")
        if normalized_key is not None and decay is None:
            raise ValueError("Normalized-key records require decay records")
        for aux in (decay, normalized_key):
            if aux is not None and (
                aux.shape != (*kg.shape[:-1], 128)
                or aux.dtype != torch.bfloat16
                or aux.device != conv.device
                or not aux.is_contiguous()
            ):
                raise ValueError("Expected contiguous BF16 RecoverSSM auxiliary records matching the key/gate cache")
        strides = (conv.stride(0), conv.stride(1), state.stride(0), corr.stride(0), kg.stride(0))
        widths = (128, 128, 128, 128, 256)
        if any(stride % width for stride, width in zip(strides, widths)):
            raise ValueError("Cache strides must be multiples of the corresponding head width")
        layout = tuple(stride // width for stride, width in zip(strides, widths)) + (
            corr.shape[2],
            kg.shape[2],
            batch_records,
            decay is not None,
            normalized_key is not None,
        )
        self.config = (layer.o_norm.eps, layer.kda_lower_bound, layout)
        self.board = torch.npu.get_device_name(conv.device)
        self.tokens_capacity = min(conv.shape[1] - 2, corr.shape[2], kg.shape[2])
        self.record_capacity = min(corr.shape[0], kg.shape[0]) if batch_records else None

        def flat(t, width):
            size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            if size % width:
                raise ValueError("Cache ends in an incomplete head row")
            return t.as_strided((size // width, width), (width, 1))

        def weight(module, expected_shape):
            w = module.weight.detach()
            if w.shape != expected_shape or w.dtype != torch.bfloat16 or w.device != conv.device:
                raise ValueError(f"Expected a BF16 weight of shape {expected_shape} on the cache device")
            return torch_npu.npu_format_cast(w, 2).contiguous()

        self.win = weight(layer.in_proj_qkvbfg_a, (24896, 4096))
        self.wo = weight(layer.o_proj, (4096, 8192))
        self.wf = weight(layer.f_b_proj, (8192, 128)).reshape(32, 256, 128)
        self.wg = weight(layer.g_b_proj, (8192, 128)).reshape(32, 256, 128)
        if hasattr(layer, "conv1d"):
            conv_weight = layer.conv1d.weight.detach().reshape(3, 64, 128, 4)
        else:
            conv_weight = torch.stack(
                [m.weight.detach().reshape(64, 128, 4) for m in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)]
            )
        self.cw = conv_weight.permute(1, 0, 3, 2).bfloat16().contiguous()
        self.a = layer.A_log.reshape(64).float().contiguous()
        self.dt = layer.dt_bias.reshape(64, 128).float().contiguous()
        self.nw = layer.o_norm.weight.reshape(128).bfloat16().contiguous()
        self.conv, self.state, self.corr, self.kg = [
            flat(t, w) for t, w in zip((conv, state, corr, kg), (128, 128, 128, 256))
        ]
        # Unused auxiliary arguments still need a valid BF16 pointer for the kernel ABI.
        unused = self.nw.view(1, 128)
        self.decay = unused if decay is None else decay.view(-1, 128)
        self.normalized_key = unused if normalized_key is None else normalized_key.view(-1, 128)

    @staticmethod
    def allocate(x):
        rows = x.shape[0]
        padded = (rows + 63) // 64 * 64
        gates = ((rows + GATE_TILE_ROWS - 1) // GATE_TILE_ROWS * GATE_TILE_ROWS, 64, 128)
        return (
            x.new_empty((padded, 24896)),
            x.new_empty((rows, 8192)),
            x.new_empty((padded, 4096)),
            x.new_empty(gates),
            x.new_empty(gates),
        )

    @torch.inference_mode()
    def __call__(self, x, metadata, workspace=None):
        rows = x.shape[0]
        if x.shape != (rows, 4096) or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.device != self.win.device:
            raise ValueError("Expected contiguous BF16 hidden states with width 4096 on the bound device")
        if metadata.ndim != 2 or metadata.shape[0] != 3 or not metadata.shape[1]:
            raise ValueError("Expected three metadata fields per request")
        if metadata.dtype != torch.int32 or not metadata.is_contiguous() or metadata.device != x.device:
            raise ValueError("Expected contiguous int32 metadata on the input device")
        batch = metadata.shape[1]
        if self.record_capacity is not None and batch > self.record_capacity:
            raise ValueError("RecoverSSM records must cover every request")
        tokens, remainder = divmod(rows, batch)
        if remainder or not 1 <= tokens <= min(16, self.tokens_capacity):
            raise ValueError("Expected 1 to 16 tokens per request within the bound cache capacity")

        buffers = self.allocate(x) if workspace is None else workspace
        if len(buffers) not in (3, 5):
            raise ValueError("Expected three or five workspace buffers")
        p, y, out = buffers[:3]
        input_rows, output_rows = projection_rows(self.board, batch, tokens)
        batch_gates, fast_math = gate_schedule(self.board, batch, tokens)
        gate_rows = (rows + GATE_TILE_ROWS - 1) // GATE_TILE_ROWS * GATE_TILE_ROWS

        def check_buffer(t, height, shape):
            if (
                t.shape[1:] != shape
                or t.shape[0] < height
                or t.dtype != x.dtype
                or t.device != x.device
                or not t.is_contiguous()
            ):
                raise ValueError("Invalid KDA workspace shape, dtype, device or strides")

        check_buffer(p, input_rows, (24896,))
        check_buffer(y, rows, (8192,))
        check_buffer(out, output_rows, (4096,))
        gate_f, gate_g = self.wf, self.wg
        if batch_gates:
            if len(buffers) == 5:
                gf, gg = buffers[3:]
                for t in (gf, gg):
                    check_buffer(t, gate_rows, (64, 128))
                gf, gg = (t[:gate_rows].view(gate_rows, 8192) for t in (gf, gg))
            else:
                gf, gg = (x.new_empty((gate_rows, 8192)) for _ in range(2))

        # The two dense projections execute as independent native GEMMs.
        activation = F.pad(x, (0, 0, 0, input_rows - rows)) if input_rows > rows else x
        torch.mm(activation, self.win.T, out=p[:input_rows])
        projected = p[:rows]
        if batch_gates:
            compile_gate()(projected, self.wf.view(8192, 128), self.wg.view(8192, 128), gf, gg)
            gate_f, gate_g = gf[:rows], gg[:rows]
        middle = compile_middle(*self.config, batch, tokens, batch_gates, fast_math)
        normalized = y[:rows]
        middle(
            projected,
            gate_f,
            gate_g,
            self.cw,
            self.conv,
            self.state,
            metadata,
            self.a,
            self.dt,
            self.nw,
            normalized,
            self.corr,
            self.kg,
            self.decay,
            self.normalized_key,
        )
        activation = F.pad(normalized, (0, 0, 0, output_rows - rows)) if output_rows > rows else normalized
        torch.mm(activation, self.wo.T, out=out[:output_rows])
        return out[:rows]


WholeKDA = FusedMiddle
