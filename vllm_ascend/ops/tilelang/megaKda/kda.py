# SPDX-License-Identifier: Apache-2.0
"""TileLang BF16 KDA verification for uniform windows of 1–16 tokens on Ascend."""

from functools import lru_cache
from types import SimpleNamespace

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

from .kda_recurrent import kda_verify_program

WEIGHT_REUSE_BATCHES_BY_TOKENS = {2: range(3, 6), 5: range(2, 5)}


def _compile(program):
    import tilelang

    return tilelang.compile(program, target="ascend", execution_backend="tvm_ffi")


@lru_cache(maxsize=128)
def compile_verify(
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
    return _compile(
        kda_verify_program(
            config,
            page_layout=layout,
            simd_convolution=simd,
            fast_math=True,
            reuse_weights=reuse_weights,
            strided_history=strided_history,
        )
    )


class FusedKDAVerify:
    """Bind the convolution, recurrent verification and gated RMSNorm kernel.

    metadata contains conv page IDs, checkpoint page IDs, and accepted lengths.
    Each column describes one request. All requests in a call must have the
    same verification length T in [1, 16]. Prepare metadata with the scheduler.
    Request-ordered records include BF16 decay and normalized-key commit caches.
    """

    def __init__(self, layer, *, records_by_request=False):
        import torch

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
        self.tuned_a5 = self.supports_tuned_device(conv.device)
        self._records_by_request = records_by_request
        self._record_capacity = min(corr.shape[0], kg.shape[0])
        self.config = (layer.o_norm.eps, layer.kda_lower_bound, layout)

        def flat(t, width):
            size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            if size % width:
                raise ValueError("Cache ends in an incomplete head row")
            return t.as_strided((size // width, width), (width, 1))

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
        return device.type == "npu" and get_current_hardware_profile().supports(HardwareCapability.TILELANG_KDA_VERIFY)

    def __call__(self, projected, f_gate, g_gate, metadata, out):
        import torch

        if projected.ndim != 2 or projected.shape[1] != 24896:
            raise ValueError("Expected merged QKV, beta, and low-rank gate projections with width 24896")
        rows = projected.shape[0]
        if any(t.shape != (rows, 8192) for t in (f_gate, g_gate, out)):
            raise ValueError("Expected projected gates and output with shape [rows, 8192]")
        if any(
            t.dtype != torch.bfloat16 or t.device != self.conv.device or not t.is_contiguous()
            for t in (projected, f_gate, g_gate, out)
        ):
            raise ValueError("Expected contiguous BF16 inputs and output on the bound cache device")
        if metadata.ndim != 2 or metadata.shape[0] != 3 or not metadata.shape[1]:
            raise ValueError("Expected three metadata fields per request")
        if metadata.dtype != torch.int32 or not metadata.is_contiguous() or metadata.device != projected.device:
            raise ValueError("Expected contiguous int32 metadata on the input device")
        batch = metadata.shape[1]
        tokens, remainder = divmod(rows, batch)
        if remainder or not 1 <= tokens <= min(16, self.tokens_capacity):
            raise ValueError("Expected 1–16 uniform tokens per request within the bound cache capacity")
        if self._records_by_request and batch > self._record_capacity:
            raise ValueError("Verification batch exceeds the request record capacity")
        tuned_six_token_batch = self.tuned_a5 and 7 <= batch <= 10 and tokens == 6
        small_long_window = 2 <= batch <= 10 and 9 <= tokens <= 11
        simd = batch >= 10 or tuned_six_token_batch or small_long_window

        # Each core can keep its convolution, decay and bias weights across requests.
        reuse_weights = self.tuned_a5 and batch in WEIGHT_REUSE_BATCHES_BY_TOKENS.get(tokens, ())
        conv = self.conv
        conv_row = self.config[2][1]
        # Group complete history rows so TileLang can transfer a head across several rows at once.
        strided_history = self.tuned_a5 and batch > 1 and conv_row > 0 and conv.shape[0] % conv_row == 0
        if strided_history:
            conv = conv.view(-1, conv_row, 128)
        middle = compile_verify(
            *self.config,
            tokens,
            single_request=batch == 1,
            simd=simd,
            vector_checkpoint=self.tuned_a5 and batch == 1 and tokens <= 4,
            reuse_weights=reuse_weights,
            records_by_request=self._records_by_request,
            strided_history=strided_history,
        )
        commit_caches = self._commit_caches if self._records_by_request else ()
        middle(
            projected,
            f_gate,
            g_gate,
            self.cw,
            conv,
            self.state,
            metadata,
            self.a,
            self.dt,
            self.nw,
            out,
            self.corr,
            self.kg,
            *commit_caches,
        )

        return out
