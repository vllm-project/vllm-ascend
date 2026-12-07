# SPDX-License-Identifier: Apache-2.0
"""TileLang BF16 KDA verification for uniform windows of 1–16 tokens on Ascend."""

from functools import lru_cache
from types import SimpleNamespace

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

from .kda_gate import GATE_TILE_ROWS, gate_projection_program
from .kda_projection import projection_program
from .kda_recurrent import small_batch_program
from .kda_recurrent_simd import small_batch_program as simd_middle_program

WEIGHT_REUSE_BATCHES_BY_TOKENS = {2: range(3, 6), 5: range(2, 5)}


def _compile(program):
    import tilelang

    return tilelang.compile(program, target="ascend", execution_backend="tvm_ffi")


@lru_cache(maxsize=128)
def compile_projection(input_size, output_size, tile_rows, tile_cols, tile_k, *, k_group=0):
    # The merged input weights are larger than L2. Retain cached lines as the panels stream through.
    weight_cache_policy = "NOTALLOC_KEEP" if (input_size, output_size) == (4096, 24896) else None
    return _compile(
        projection_program(
            input_size,
            output_size,
            tile_rows,
            tile_cols,
            tile_k,
            k_group=k_group,
            weight_cache_policy=weight_cache_policy,
        )
    )


@lru_cache(maxsize=1)
def compile_gates():
    return _compile(gate_projection_program(SimpleNamespace(heads=64, dim=128)))


@lru_cache(maxsize=128)
def compile_middle(
    eps,
    lower_bound,
    layout,
    tokens,
    *,
    single_request,
    simd,
    vector_checkpoint,
    reuse_weights,
    records_by_request,
    strided_history=False,
):
    config = SimpleNamespace(
        eps=eps,
        lower_bound=lower_bound,
        batch=1 if single_request else 2,
        tokens=tokens,
        heads=64,
        hidden=4096,
        dim=128,
        vector_checkpoint=vector_checkpoint,
        records_by_request=records_by_request,
    )
    program = simd_middle_program if simd else small_batch_program
    return _compile(
        program(
            config,
            page_layout=layout,
            batch_gates=not (single_request and tokens <= 8),
            fast_math=True,
            reuse_weights=reuse_weights,
            strided_history=strided_history,
        )
    )


class WholeKDA:
    """Bind a fused BF16 KDA middle stage and separate endpoint projections.

    metadata contains conv page IDs, checkpoint page IDs, and accepted lengths.
    Each column describes one request. All requests in a call must have the
    same verification length T in [1, 16]. Prepare metadata with the scheduler.
    Request-ordered records include BF16 decay and normalized-key commit caches.
    """

    def __init__(self, layer, batch=None, *, records_by_request=False):
        import torch
        import torch_npu

        if records_by_request:
            conv, state = layer.kv_cache
            records = layer.recoverssm_records
            corr, kg = records.correction, records.key_gate
        else:
            conv, state, corr, kg = layer.kv_cache
        if layer._conv_state_dim_first:
            conv = conv.transpose(-1, -2)
        if (
            conv.ndim != 3
            or conv.shape[2] != 3 * 64 * 128
            or conv.stride(2) != 1
            or state.shape[1:] != (64, 128, 128)
            or corr.ndim != 4
            or corr.shape[1] != 64
            or corr.shape[3] != 128
            or kg.ndim != 4
            or kg.shape[1] != 64
            or kg.shape[3] != 256
            or any(not t.size(0) or not t[0].is_contiguous() for t in (state, corr, kg))
            or conv.dtype != torch.bfloat16
            or state.dtype != torch.float32
            or corr.dtype != torch.float32
            or kg.dtype != torch.bfloat16
        ):
            raise ValueError("Unsupported ReplaySSM page layout")
        strides = (conv.stride(0), conv.stride(1), state.stride(0), corr.stride(0), kg.stride(0))
        widths = (128, 128, 128, 128, 256)
        if any(stride % width for stride, width in zip(strides, widths)):
            raise ValueError("Cache strides must be multiples of the corresponding head width")
        # Record pages can be sized for a longer window than the current request.
        layout = tuple(stride // width for stride, width in zip(strides, widths)) + (corr.shape[2], kg.shape[2])
        self.tokens_capacity = min(conv.shape[1] - 2, corr.shape[2], kg.shape[2])
        self.atlas_850e = self.supports_tuned_device(conv.device)
        self._records_by_request = records_by_request
        self._record_capacity = min(corr.shape[0], kg.shape[0])
        self.config = (layer.o_norm.eps, layer.kda_lower_bound, layout)

        def flat(t, width):
            size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            if size % width:
                raise ValueError("Cache ends in an incomplete head row")
            return t.as_strided((size // width, width), (width, 1))

        def weight(module):
            return torch_npu.npu_format_cast(module.weight, 2).contiguous()

        if records_by_request:
            commit_caches = (records.decay_cache, records.normalized_key_cache)
            commit_shape = (*kg.shape[:-1], kg.size(-1) // 2)
            # Match the key/gate row numbering and use the same JIT shape parameter.
            if not kg.is_contiguous() or any(
                cache is None
                or cache.shape != commit_shape
                or cache.dtype != torch.bfloat16
                or cache.device != kg.device
                or not cache.is_contiguous()
                for cache in commit_caches
            ):
                raise ValueError("Unsupported ReplaySSM commit cache layout")
            self._commit_caches = tuple(flat(cache, commit_shape[-1]) for cache in commit_caches)

        self.win = weight(layer.in_proj_qkvbfg_a)
        self.wo = weight(layer.o_proj)
        self.wf = weight(layer.f_b_proj).reshape(32, 256, 128)
        self.wg = weight(layer.g_b_proj).reshape(32, 256, 128)
        if records_by_request:
            self.cw = layer._merged_conv_weight.view(4, 3, 64, 128).permute(2, 1, 0, 3).contiguous()
        else:
            self.cw = (
                torch.stack(
                    [m.weight.reshape(64, 128, 4) for m in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)], dim=1
                )
                .permute(0, 1, 3, 2)
                .bfloat16()
                .contiguous()
            )
        self.a = layer.A_log.reshape(64).float().contiguous()
        self.dt = layer.dt_bias.reshape(64, 128).float().contiguous()
        self.nw = layer.o_norm.weight.reshape(128).bfloat16().contiguous()
        self.conv, self.state, self.corr, self.kg = [
            flat(t, w) for t, w in zip((conv, state, corr, kg), (128, 128, 128, 256))
        ]

    @staticmethod
    def supports_tuned_device(device):
        return device.type == "npu" and get_current_hardware_profile().supports(HardwareCapability.TILELANG_WHOLE_KDA)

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

    def __call__(self, x, metadata, workspace=None):
        import torch

        rows = x.shape[0]
        if x.shape != (rows, 4096) or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("Expected contiguous BF16 hidden states with width 4096")
        if metadata.ndim != 2 or metadata.shape[0] != 3 or not metadata.shape[1]:
            raise ValueError("Expected three metadata fields per request")
        if metadata.dtype != torch.int32 or not metadata.is_contiguous() or metadata.device != x.device:
            raise ValueError("Expected contiguous int32 metadata on the input device")
        batch = metadata.shape[1]
        tokens, remainder = divmod(rows, batch)
        if remainder or not 1 <= tokens <= min(16, self.tokens_capacity):
            raise ValueError("Expected 1–16 uniform tokens per request within the bound cache capacity")
        if self._records_by_request and batch > self._record_capacity:
            raise ValueError("Verification batch exceeds the request record capacity")
        buffers = self.allocate(x) if workspace is None else workspace
        if len(buffers) not in (3, 5):
            raise ValueError("Expected three or five WholeKDA workspace buffers")
        p, y, out, *gate_buffers = buffers
        m = (rows + 15) // 16 * 16
        if m > 512:
            # Keep the last complete M tile within the 64-row-padded workspace.
            padded_rows = (rows + 63) // 64 * 64
            m = next(tile for tile in range(512, 63, -16) if (rows + tile - 1) // tile * tile <= padded_rows)
        tuned_six_token_batch = self.atlas_850e and 7 <= batch <= 10 and tokens == 6
        if tuned_six_token_batch:
            m = 64
        small_long_window = 2 <= batch <= 10 and 9 <= tokens <= 11
        simd = batch >= 10 or tuned_six_token_batch or small_long_window

        # Fit the FP32 input accumulator in 256 KiB of L0C.
        n = 784 if m <= 80 else 400 if m <= 160 else 272 if m <= 240 else 208
        if m > 304:
            n = (65536 // m) // 16 * 16
        compile_projection(4096, 24896, m, n, 256 if m in (96, 112) else 128)(x, self.win, p)
        projected = p[:rows]

        inline_gates = batch == 1 and tokens <= 8
        if inline_gates:
            wf, wg = self.wf, self.wg
        else:
            if not gate_buffers:
                gate_rows = (rows + GATE_TILE_ROWS - 1) // GATE_TILE_ROWS * GATE_TILE_ROWS
                gate_buffers = [x.new_empty((gate_rows, 64, 128)) for _ in range(2)]
            gf, gg = (buffer.view(-1, 8192) for buffer in gate_buffers)
            compile_gates()(projected, self.wf.view(8192, 128), self.wg.view(8192, 128), gf, gg)
            wf, wg = gf[:rows], gg[:rows]

        # Each core can keep its convolution, decay and bias weights across requests.
        reuse_weights = self.atlas_850e and batch in WEIGHT_REUSE_BATCHES_BY_TOKENS.get(tokens, ())
        conv = self.conv
        conv_row = self.config[2][1]
        # Group complete history rows so TileLang can transfer a head across several rows at once.
        strided_history = self.atlas_850e and batch > 1 and conv_row > 0 and conv.shape[0] % conv_row == 0
        if strided_history:
            conv = conv.view(-1, conv_row, 128)
        middle = compile_middle(
            *self.config,
            tokens,
            single_request=batch == 1,
            simd=simd,
            vector_checkpoint=self.atlas_850e and batch == 1 and tokens <= 4,
            reuse_weights=reuse_weights,
            records_by_request=self._records_by_request,
            strided_history=strided_history,
        )
        commit_caches = self._commit_caches if self._records_by_request else ()
        middle(
            projected,
            wf,
            wg,
            self.cw,
            conv,
            self.state,
            metadata,
            self.a,
            self.dt,
            self.nw,
            y,
            self.corr,
            self.kg,
            *commit_caches,
        )

        if self.atlas_850e and m == 16 and tokens <= 8 and (batch, tokens) != (2, 6):
            # The minimum M tile leaves room for longer double-buffered K panels.
            compile_projection(8192, 4096, m, 128, 512)(y, self.wo, out)
        else:
            k_group = 0
            if self.atlas_850e and batch <= 10:
                if tuned_six_token_batch:
                    k_group = 1
                elif tokens in (1, 6, 10) or (batch >= 9 and tokens == 8):
                    k_group = 4
            compile_projection(8192, 4096, m, 128, 256 if m <= 304 else 128, k_group=k_group)(y, self.wo, out)
        return out[:rows]


SplitWholeKDA = WholeKDA
