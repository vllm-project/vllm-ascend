# SPDX-License-Identifier: Apache-2.0
"""Split-projection BF16 KDA verify for uniform windows of 1–16 tokens on Ascend."""

from contextlib import suppress
from functools import lru_cache
from types import SimpleNamespace

import regex as re
import tilelang.ascend.language as T

from .kda_diagonal import diagonal_replay
from .kda_gate import gate_projection_program
from .kda_projection import pack_weight, program
from .kda_recurrent import commit_cache_abi, small_batch_program
from .kda_recurrent_simd import small_batch_program as simd_middle_program

WEIGHT_REUSE_BATCHES_BY_TOKENS = {2: range(3, 6), 5: range(2, 5)}


def abi_program(c):
    B, L, hidden_size, H, D = T.dynamic("B"), c.tokens, 4096, 64, 128
    PITCH = 3 * H * D + H + 2 * D
    gate_shape = (H // 2, 2 * D, D)
    cs_shape = (T.dynamic("conv_rows"), D)
    state_shape = (T.dynamic("state_rows"), D)
    corr_shape = (T.dynamic("correction_rows"), D)
    kg_shape = (T.dynamic("kg_rows"), 2 * D)
    commit_shape = (kg_shape[0], D)
    metadata_shape = (3, B)
    M, CORES = 64, 32
    PCOLS = PITCH

    @T.prim_func
    def main(
        X: T.Tensor((B * L, hidden_size), "bfloat16"),  # type: ignore[valid-type]
        Wi: T.Tensor((hidden_size // 16, PITCH, 16), "bfloat16"),  # type: ignore[valid-type]
        Wo: T.Tensor((H * D // 16, hidden_size, 16), "bfloat16"),  # type: ignore[valid-type]
        Out: T.Tensor((T.ceildiv(B * L, M) * M, hidden_size), "bfloat16"),  # type: ignore[valid-type]
        P: T.Tensor((T.ceildiv(B * L, M) * M, PCOLS), "bfloat16"),  # type: ignore[valid-type]
        WF: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
        WG: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
        CW: T.Tensor((H, 3, 4, D), "bfloat16"),  # type: ignore[valid-type]
        CS: T.Tensor(cs_shape, "bfloat16"),  # type: ignore[valid-type]
        State: T.Tensor(state_shape, "float32"),  # type: ignore[valid-type]
        Accepted: T.Tensor(metadata_shape, "int32"),  # type: ignore[valid-type]
        A: T.Tensor((H,), "float32"),  # type: ignore[valid-type]
        DT: T.Tensor((H, D), "float32"),  # type: ignore[valid-type]
        NW: T.Tensor((D,), "bfloat16"),  # type: ignore[valid-type]
        Y: T.Tensor((B * L, H * D), "bfloat16"),  # type: ignore[valid-type]
        Correction: T.Tensor(corr_shape, "float32"),  # type: ignore[valid-type]
        GF: T.Tensor((T.ceildiv(B * L, 32) * 32, H, D), "bfloat16"),  # type: ignore[valid-type]
        GG: T.Tensor((T.ceildiv(B * L, 32) * 32, H, D), "bfloat16"),  # type: ignore[valid-type]
        KG: T.Tensor(kg_shape, "bfloat16"),  # type: ignore[valid-type]
        CommitDecay: T.Tensor(commit_shape, "bfloat16"),  # type: ignore[valid-type]
        CommitKey: T.Tensor(commit_shape, "bfloat16"),  # type: ignore[valid-type]
    ):
        with T.MixedKernel(CORES, sids=2) as (bx, sid):
            # Preserve tensor and shape arguments for the Cython launch adapter.
            operand = T.alloc_l1((32, 16), "bfloat16")
            accum = T.alloc_l0c((32, 32), "float32")
            shared = T.alloc_shared((16, 32), "float32")
            T.copy(X[:32, :16], operand)
            T.gemm(operand, operand, accum, transpose_B=True, clear_accum=True)
            T.dual_copy(accum, shared)
            tmp = T.alloc_shared((1,), "float32")
            with T.SimtVF(threads=1):
                tmp[0] = (
                    T.cast(B + CS.shape[0] + State.shape[0] + Correction.shape[0] + KG.shape[0], "float32")
                    + T.cast(X[0, 0], "float32")
                    + T.cast(Wi[0, 0, 0], "float32")
                    + T.cast(Wo[0, 0, 0], "float32")
                    + T.cast(P[0, 0], "float32")
                    + T.cast(WF[0, 0, 0], "float32")
                    + T.cast(WG[0, 0, 0], "float32")
                    + T.cast(CW[0, 0, 0, 0], "float32")
                    + T.cast(CS[0, 0], "float32")
                    + State[0, 0]
                    + T.cast(Accepted[0, 0], "float32")
                    + A[0]
                    + DT[0, 0]
                    + T.cast(NW[0], "float32")
                    + T.cast(Y[0, 0], "float32")
                    + Correction[0, 0]
                    + T.cast(GF[0, 0, 0], "float32")
                    + T.cast(GG[0, 0, 0], "float32")
                    + T.cast(KG[0, 0], "float32")
                )
                if c.records_by_request:
                    tmp[0] += T.cast(CommitDecay[0, 0], "float32") + T.cast(CommitKey[0, 0], "float32")
            with T.SimtVF(threads=1):
                Out[0, 0] = T.cast(tmp[0] + shared[0, 0], "bfloat16")

    return commit_cache_abi(main, c.records_by_request)


def compose(c, layout, lower, *, part, reuse_weights=False):
    names = ("q", "g", "mid", "o")
    m = c.tile_rows
    # Each phase reuses the physical L1, UB and L0 buffers.
    n = 784 if m <= 80 else 400 if m <= 160 else 272 if m <= 240 else 208
    if m > 304:
        # Fit the FP32 M x N accumulator in 256 KiB of L0C.
        n = (65536 // m) // 16 * 16
    out_k = 256 if m <= 304 else 128
    mid_program = simd_middle_program if c.simd else small_batch_program
    # Long windows need a 32-row Q/K operand. Stage their gates separately
    # so the two gate accumulators do not share the recurrent Vector buffer.
    inline_gates = c.batch == 1 and c.tokens <= 8
    funcs = (
        lambda c, layout: program(4096, 24896, m, n, 256 if m in (96, 112) else 128, tokens=c.tokens, cache_hint=4),
        lambda c, layout: gate_projection_program(c),
        lambda c, layout: mid_program(
            c,
            page_layout=layout,
            batch_gates=not inline_gates,
            fast_math=True,
            reuse_weights=reuse_weights,
            strided_history=c.strided_history,
        ),
        lambda c, layout: program(8192, 4096, m, 128, out_k, tokens=c.tokens, k_group=c.output_k_group),
    )
    helpers = {}
    calls = {}
    all_args: dict[str, str] = {}
    shared_bytes = 0
    for name, make in zip(names, funcs):
        phase = lower(make(c, layout))
        source = phase.kernel_source
        for f in phase.device_mod.functions.values():
            shared_bytes = max(shared_bytes, int(f.attrs.get("dyn_shared_memory_buf", 0)))
        sig = re.search(r'extern "C" __global__ .*?void main_kernel\(([^)]*)\) \{', source)
        if not sig:
            raise RuntimeError("Unrecognized TileLang Ascend entry signature")
        fields = [field.strip() for field in sig[1].split(",")]
        args = [field.rsplit(" ", 1)[-1] for field in fields]
        rename = (
            {"X": "X", "W": "Wi", "Y": "P", "Meta": "Accepted"}
            if name == "q"
            else ({"X": "Y", "W": "Wo", "Y": "Out", "Meta": "Accepted"} if name == "o" else {})
        )
        if name == "mid" and not inline_gates:
            rename = {"WF": "GF", "WG": "GG"}
        if name == "mid" and c.strided_history:
            # The caller keeps its flat cache view. The strided DMA addresses it in groups of conv_row rows.
            conv_row = layout[1]
            rename["conv_blocks"] = f"(conv_rows / {conv_row} + (conv_rows % {conv_row} != 0))"
            all_args["conv_rows"] = "int32_t conv_rows"
        if name == "g":
            rename = {"rows": f"(B * {c.tokens})"}
        mapped = [rename.get(a, a) for a in args]
        all_args.update(
            (m, re.sub(r"\b" + a + r"$", m, field)) for a, m, field in zip(args, mapped, fields) if m.isidentifier()
        )
        calls[name] = "piece_" + name + "(" + ", ".join(mapped) + ");\n"
        source = (
            source[: sig.start()] + "__aicore__ inline void piece_" + name + "(" + sig[1] + ") {" + source[sig.end() :]
        ).replace("  asc_init();", "")
        source = source.replace("main_kernel_", "piece_" + name + "_")
        if name in ("q", "o"):
            source = source.replace("compact_nz_weight", name + "_compact_nz_weight").replace(
                "global_nz_weight", name + "_global_nz_weight"
            )
        helpers[name] = source
    fields = sorted(all_args, key=lambda n: ("*" not in all_args[n], n))
    sign = ", ".join(all_args[k] for k in fields)
    fence = "asc_sync_pipe(PIPE_ALL);\n"
    selected = []
    vb = ""
    if part == "output":
        selected = [helpers["o"]]
        cb = calls["o"] + fence
    elif part in ("input", "balanced_input"):
        selected = [helpers["q"]]
        cb = calls["q"] + fence
        if c.paired:
            from .kda_batch10 import paired_projection

            with suppress(ValueError):
                projection, cb = paired_projection(helpers["q"], balanced=part == "balanced_input")
                selected = [projection]
    elif part == "middle":
        gates = ""
        if not inline_gates:
            selected.append(helpers["g"])
            gates = calls["g"] + fence + "asc_sync_inter_arrive(PIPE_FIX,15); asc_sync_inter_wait(PIPE_FIX,15);\n"
        middle = helpers["mid"]
        start = "asc_sync_intra_arrive(PIPE_FIX,10); asc_sync_intra_arrive(PIPE_FIX,26);\n"
        cb = gates + start + calls["mid"] + fence
        vb = "asc_sync_intra_wait(PIPE_MTE2,10);\n" + calls["mid"] + fence
        if c.paired:
            from .kda_batch10 import schedule_batch10

            # If the installed TileLang lowering changes, use the general recurrence schedule.
            with suppress(ValueError):
                middle, cb, vb = schedule_batch10(middle, calls["mid"], layout)
                selected.clear()
        if c.diagonal:
            middle = diagonal_replay(middle, 16 if c.tokens <= 8 else 32)
        selected.append(middle)
    else:
        raise ValueError(f"Unknown WholeKDA launch: {part}")

    for tag, body in [("c", cb), ("v", vb)]:
        selected.append(
            "__aicore__ inline int fused_tilelang_body_" + tag + "(" + sign + ") {\n" + body + "return 0;\n}"
        )
    return "\n".join(selected), shared_bytes, fields


@lru_cache(maxsize=128)
def compile_hybrid(
    eps,
    lower_bound,
    layout,
    m,
    single,
    simd,
    paired,
    diagonal,
    strided_history,
    tokens,
    output_k_group=0,
    vector_checkpoint=False,
    *,
    part,
    reuse_weights=False,
    records_by_request=False,
):
    from tilelang.jit.kernel import JITKernel

    cfg = SimpleNamespace(
        eps=eps,
        lower_bound=lower_bound,
        batch=1 if single else 2,
        tile_rows=m,
        simd=simd,
        paired=paired,
        diagonal=diagonal,
        strided_history=strided_history,
        vector_checkpoint=vector_checkpoint,
        output_k_group=output_k_group,
        records_by_request=records_by_request,
        tokens=tokens,
        heads=64,
        hidden=4096,
        dim=128,
    )

    class ComposedKernel(JITKernel):
        def _compile_artifact(self, *args, **kwargs):
            lower = super()._compile_artifact
            helpers, shared_bytes, callee_fields = compose(
                cfg, layout, lambda f: lower(f, *args[1:], **kwargs), part=part, reuse_weights=reuse_weights
            )
            artifact = lower(*args, **kwargs)
            for symbol, func in list(artifact.device_mod.functions.items()):
                artifact.device_mod.update_func(symbol, func.with_attr("dyn_shared_memory_buf", shared_bytes))
            sig = re.search(r'extern "C" __global__ .*?void main_kernel\(([^)]*)\) \{', artifact.kernel_source)
            if sig is None:
                raise RuntimeError("Unrecognized TileLang Ascend entry signature")
            assert "__mix__(1, 2)" in sig[0], "Adapter must launch paired Cube and Vector cores"
            fields = [field.strip().rsplit(" ", 1)[-1] for field in sig[1].split(",")]
            assert callee_fields == fields, (callee_fields, fields)
            params = ", ".join(fields)
            entry = (
                sig[0]
                + "\nasc_init();\nif ASC_IS_AIC { fused_tilelang_body_c("
                + params
                + "); }\nif ASC_IS_AIV { fused_tilelang_body_v("
                + params
                + "); }\n}\n"
            )
            artifact.kernel_source = helpers + "\n" + entry
            return artifact

    return ComposedKernel(abi_program(cfg), target="ascend", execution_backend="cython")


@lru_cache(maxsize=8)
def compile_short_output(tokens):
    from tilelang.jit.kernel import JITKernel

    projection = program(8192, 4096, 16, 128, 512, tokens=tokens)
    return JITKernel(projection, target="ascend", execution_backend="cython")


class WholeKDA:
    """Bind a fused BF16 KDA middle stage and separate endpoint projections.

    metadata contains conv page IDs, checkpoint page IDs, and accepted lengths.
    Each column describes one request. All requests in a call must have the
    same verification length T in [1, 16]. Prepare metadata with the scheduler.
    Request-ordered records include BF16 decay and normalized-key commit caches.
    """

    def __init__(self, layer, batch=None, *, vendor_gemm=False, records_by_request=False):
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

        self._vendor_gemm = vendor_gemm
        input_weight, output_weight = weight(layer.in_proj_qkvbfg_a), weight(layer.o_proj)
        if vendor_gemm:
            self._input_weight_t, self._output_weight_t = input_weight.t(), output_weight.t()
            # The middle launch retains the endpoint arguments in its ABI but
            # never reads them when vendor GEMMs are used.
            self.win = input_weight.view(256, 24896, 16)
            self.wo = output_weight.view(512, 4096, 16)
        else:
            self.win = pack_weight(input_weight, 0, 0)
            self.wo = pack_weight(output_weight, 0, 0)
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
        import torch

        return torch.npu.get_device_name(device) == "Ascend950DT_9581"

    @staticmethod
    def allocate(x):
        rows = x.shape[0]
        padded = (rows + 63) // 64 * 64
        gates = (((rows + 31) // 32) * 32, 64, 128)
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
        if len(buffers) == 3:
            gate_shape = ((rows + 31) // 32 * 32, 64, 128)
            buffers = (*buffers, x.new_empty(gate_shape), x.new_empty(gate_shape))
        p, y, out, gf, gg = buffers
        m = (rows + 15) // 16 * 16
        if m > 512:
            # Both projections store complete M tiles. Choose the widest tile
            # whose final store fits the caller's 64-row-padded workspace.
            padded_rows = (rows + 63) // 64 * 64
            m = next(tile for tile in range(512, 63, -16) if (rows + tile - 1) // tile * tile <= padded_rows)
        paired = self.atlas_850e and 7 <= batch <= 10 and tokens == 6
        if paired:
            m = 64
        small_long_window = 2 <= batch <= 10 and 9 <= tokens <= 11
        simd = batch >= 10 or paired or small_long_window
        diagonal = small_long_window or (2 <= batch <= 10 and tokens == 1) or (7 <= batch <= 10 and tokens == 6)
        conv_row = self.config[2][1]
        strided_history = conv_row > 0 and 2 <= batch <= 10 and tokens == 6 and not paired
        # Padding between successive Q/K/V history rows makes individual row transfers expensive.
        if small_long_window and conv_row > 3 * 64:
            strided_history = True
        output_k_group = 0
        if self.atlas_850e and 1 <= batch <= 10 and tokens in (1, 6, 10):
            output_k_group = 1 if paired else 4
        vector_checkpoint = self.atlas_850e and batch == 1 and tokens <= 4
        schedule = (
            *self.config,
            m,
            batch == 1,
            simd,
            paired,
            diagonal,
            strided_history,
            tokens,
            output_k_group,
        )
        args = (
            x,
            self.win,
            self.wo,
            out,
            p,
            self.wf,
            self.wg,
            self.cw,
            self.conv,
            self.state,
            metadata,
            self.a,
            self.dt,
            self.nw,
            y,
            self.corr,
            gf,
            gg,
            self.kg,
        )
        if self._vendor_gemm:
            torch.mm(x, self._input_weight_t, out=p[:rows])
        else:
            input_part = "balanced_input" if paired and batch == 7 else "input"
            compile_hybrid(*schedule, vector_checkpoint=vector_checkpoint, part=input_part)(*args)

        # Each core revisits the same head pair across requests. Keep its
        # convolution, decay, and bias weights resident across short batches.
        reuse_weights = self.atlas_850e and batch in WEIGHT_REUSE_BATCHES_BY_TOKENS.get(tokens, ())
        middle_args = (*args, *self._commit_caches) if self._records_by_request else args
        compile_hybrid(
            *schedule,
            vector_checkpoint=vector_checkpoint,
            part="middle",
            reuse_weights=reuse_weights,
            records_by_request=self._records_by_request,
        )(*middle_args)

        # Keep the staggered output schedule for two six-token requests.
        short_output = self.atlas_850e and m == 16 and batch <= 10 and tokens <= 8 and (batch, tokens) != (2, 6)
        if self._vendor_gemm:
            torch.mm(y[:rows], self._output_weight_t, out=out[:rows])
        elif short_output:
            # The minimum M tile leaves room for longer double-buffered K panels.
            compile_short_output(tokens)(y, self.wo, out, metadata[2])
        else:
            compile_hybrid(*schedule, vector_checkpoint=vector_checkpoint, part="output")(*args)
        return out[:rows]


SplitWholeKDA = WholeKDA
