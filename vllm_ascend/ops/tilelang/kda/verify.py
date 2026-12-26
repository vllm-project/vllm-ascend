# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang KDA RecoverSSM Verify for GLM-5.3-Flash."""

# Evaluate PrimFunc annotations in factory scope so dynamic buffer extents
# remain available to TileLang; postponed annotations lose those local names.

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ops.tilelang import is_ascend_tilelang_available
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.tilelang.kda.commit import CommitKernel, CommitLayout
from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify as _fallback_verify

if TYPE_CHECKING:
    from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords
    from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace

BETA_ALIGNMENT = 16  # BF16 MTE rows start on a 32-byte UB boundary.
HEAD_DIM = 128
PROBE_ROWS = 16  # A Cube projection tile holds both Q and K probes for up to eight tokens.
SUPPORTED_VERIFY_WINDOWS = range(2, PROBE_ROWS // 2 + 1)
SIMT_THREADS = 128

VERIFY_QKV_PROJECTIONS = 3
GLM_CONV_WIDTH = 4
MAX_VERIFY_HEADS = 128  # Bound the beta staging buffers for the model-specific fast path.
MAX_INDEX = torch.iinfo(torch.int32).max
VERIFY_OWNER_ATTRIBUTE = "_ascend_tilelang_kda_verify"


@dataclass(frozen=True)
class VerifyLayout:
    """Code-generation layout; checkpoint capacity is a runtime extent."""

    device: torch.device
    heads: int
    window: int
    state_row_stride: int
    cube_cores: int


@dataclass(frozen=True)
class VerifyCompileKey:
    """Modes that change the Verify program for a bound layout."""

    bounded: bool
    norm_eps: float | None = None


class VerifyKernel(AscendTileLangJitKernel[VerifyCompileKey]):
    """Immutable compiled executors shared only within one NPU worker/layout."""

    def __init__(self, layout: VerifyLayout):
        super().__init__()
        self.layout = layout

    def get_warmup_keys(self, keys):
        return keys

    def warmup_inputs(self, compile_key):
        # PrimFunc compilation needs descriptors only, with no device allocation.
        return {}

    def compile(self, key: VerifyCompileKey) -> None:
        if key in self._compiled_cache:
            self._check_device()
            return
        import tilelang

        layout = self.layout
        with torch.npu.device(layout.device):
            self._check_device()
            primitive = _make_kda_verify_kernel(
                window_size=layout.window,
                num_heads=layout.heads,
                state_row_stride=layout.state_row_stride,
                use_lower_bound=key.bounded,
                num_cube_cores=layout.cube_cores,
                norm_eps=key.norm_eps,
            )
            self._compiled_cache[key] = tilelang.compile(
                primitive,
                target="ascend",
                execution_backend="tvm_ffi",
                pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
            )

    def executor(self, key: VerifyCompileKey):
        # This explicit PrimFunc path bypasses the base launch() method;
        # cached executors still belong to exactly one worker device.
        self._check_device()
        # A missing specialization must never compile while ACL is capturing.
        if key not in self._compiled_cache and torch.npu.is_current_stream_capturing():
            return None
        return self._get_or_compile(key)


class KDAParallelVerify:
    """Bind a worker-local kernel and reuse the output in this execution slot."""

    def __init__(
        self,
        capacity: int,
        heads: int,
        window: int,
        device: torch.device,
    ):
        self.capacity, self.heads, self.window = capacity, heads, window
        self.device = device
        self.cube_cores = int(torch.npu.get_device_properties(self.device).cube_core_num)
        self.kernel: VerifyKernel | None = None
        self._output_buffer()

    def _output_buffer(self) -> torch.Tensor:
        return current_workspace_manager().get_persistent_resource(
            ("ascend_kda_verify_output", self.device, self.capacity, self.heads, self.window),
            lambda: torch.empty(
                (1, self.capacity * self.window, self.heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
            ),
        )

    def output(self, value: torch.Tensor) -> torch.Tensor:
        """Borrow output storage until the next Verify in this execution slot.

        Callers consume the result on the model stream before the next layer.
        Workspace lanes and ubatches retain separate addresses for replay.
        """
        return self._output_buffer()[:, : value.shape[1]]

    def layout(self, state: torch.Tensor) -> VerifyLayout | None:
        if (
            state.device != self.device
            or state.dtype != torch.float32
            or state.ndim != 4
            or state.shape[0] == 0
            or state.shape[1:] != (self.heads, HEAD_DIM, HEAD_DIM)
            or state.stride()[1:] != (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
            or state.stride(0) < self.heads * HEAD_DIM * HEAD_DIM
            or state.stride(0) % HEAD_DIM
        ):
            return None
        rows = (state.shape[0] - 1) * state.stride(0) // HEAD_DIM + self.heads * HEAD_DIM
        # The reference's scalar row arithmetic uses signed 32-bit indices.
        if rows > MAX_INDEX:
            return None
        return VerifyLayout(
            self.device,
            self.heads,
            self.window,
            state.stride(0) // HEAD_DIM,
            self.cube_cores,
        )

    def bind(self, state: torch.Tensor, kernels: dict[VerifyLayout, VerifyKernel]) -> None:
        layout = self.layout(state)
        if layout is None:
            self.kernel = None
            return
        if layout not in kernels:
            kernels[layout] = VerifyKernel(layout)
        self.kernel = kernels[layout]

    def register_warmup(self, bounded: bool, conv_key: VerifyCompileKey | None = None) -> None:
        if self.kernel is None:
            return
        keys = [VerifyCompileKey(bounded=bounded)]
        if conv_key is not None:
            keys.append(conv_key)
        self.kernel.register_warmup(tuple(keys))

    def __call__(
        self,
        q,
        k,
        v,
        raw_g,
        beta,
        a_log,
        bias,
        lower_bound,
        state,
        correction,
        kg,
        starts,
        indices,
        out,
        decay,
        normalized_key,
    ):
        kernel = self.kernel
        if kernel is None or kernel.layout != self.layout(state):
            return None
        if not self._eligible(
            q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key
        ):
            return None
        batch = indices.shape[0]
        key = VerifyCompileKey(bounded=lower_bound is not None)
        executor = kernel.executor(key)
        if executor is None:
            return None
        if out is None:
            out = self.output(v)
        total_rows = (state.shape[0] - 1) * kernel.layout.state_row_stride + self.heads * HEAD_DIM
        state_flat = state.as_strided((total_rows, HEAD_DIM), (HEAD_DIM, 1))
        executor(
            q,
            k,
            v,
            raw_g,
            beta,
            a_log,
            bias.view(self.heads, HEAD_DIM),
            state_flat,
            correction[:batch],
            kg[:batch],
            out,
            decay[:batch],
            normalized_key[:batch],
            starts,
            indices,
            lower_bound or 0.0,
            NULL_BLOCK_ID,
        )
        return out

    def _eligible_records(
        self, tokens, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key
    ):
        # Keep layout checks needed for safe kernel addressing and fallback.
        if indices.ndim != 1 or starts.ndim != 1:
            return False
        batch, heads, window = indices.shape[0], self.heads, self.window
        if (
            not 0 < batch <= self.capacity
            or raw_g.shape != (1, tokens, heads, HEAD_DIM)
            or beta.shape != (1, tokens, heads)
            or starts.shape[0] != batch + 1
            or not 0 < tokens <= batch * window
            or a_log.shape != (heads,)
            or bias.numel() != heads * HEAD_DIM
            or correction.shape != (self.capacity, heads, window, HEAD_DIM)
            or kg.shape != (self.capacity, heads, window, 2 * HEAD_DIM)
        ):
            return False
        if any(t is None or t.device != self.device or t.dtype != torch.float32 for t in (decay, normalized_key)):
            return False
        if out is not None and (
            out.shape != raw_g.shape
            or out.device != raw_g.device
            or out.dtype != raw_g.dtype
            or not out.is_contiguous()
        ):
            return False
        tensors = (raw_g, beta, kg)
        if any(t is None or t.device != self.device or t.dtype != torch.bfloat16 for t in tensors):
            return False
        if any(t.device != self.device or t.dtype != torch.float32 for t in (a_log, bias, correction)):
            return False
        if starts.device != self.device or indices.device != self.device:
            return False
        if raw_g.stride()[2:] != (HEAD_DIM, 1):
            return False
        if starts.dtype != torch.int32 or starts.stride(0) != 1 or indices.dtype != torch.int32:
            return False
        if indices.stride(0) <= 0 or raw_g.stride(1) < heads * HEAD_DIM:
            return False
        if beta.stride(2) != 1 or beta.stride(1) < heads:
            return False
        if (tokens - 1) * beta.stride(1) + heads > MAX_INDEX:
            return False
        if not all(t.is_contiguous() for t in (a_log, bias, correction, kg, decay, normalized_key)):
            return False
        return decay.shape == normalized_key.shape == correction.shape

    def _eligible(self, q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key):
        if q.ndim != 4 or not self._eligible_records(
            q.shape[1], raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key
        ):
            return False
        if any(
            t.shape != raw_g.shape
            or t.device != self.device
            or t.dtype != torch.bfloat16
            or t.stride()[2:] != (HEAD_DIM, 1)
            for t in (q, k, v)
        ):
            return False
        return q.stride(1) == k.stride(1) == v.stride(1) and q.stride(1) >= self.heads * HEAD_DIM


def prepared_verify(correction: torch.Tensor) -> KDAParallelVerify | None:
    return getattr(correction, VERIFY_OWNER_ATTRIBUTE, None)


@dataclass
class VerifyBinding:
    """One layer's operands and ordinary Commit implementation for a KV binding."""

    owner: KDAParallelVerify
    records: "AscendKDARecords"
    lower_bound: float | None
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    conv_weight: torch.Tensor | None
    norm_weight: torch.Tensor | None
    norm_eps: float | None
    commit: CommitKernel | None = None
    conv_key: VerifyCompileKey | None = field(init=False)

    def __post_init__(self) -> None:
        self.conv_key = self._conv_key()

    def _conv_key(self) -> VerifyCompileKey | None:
        owner = self.owner
        weight, norm = self.conv_weight, self.norm_weight
        if weight is None or norm is None:
            return None
        if weight.shape != (GLM_CONV_WIDTH, VERIFY_QKV_PROJECTIONS * owner.heads * HEAD_DIM):
            return None
        if norm.shape != (HEAD_DIM,) or any(
            t.device != owner.device or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (weight, norm)
        ):
            return None
        return VerifyCompileKey(bounded=self.lower_bound is not None, norm_eps=self.norm_eps)


def try_glm_conv_verify(
    binding: VerifyBinding | None,
    qkv: torch.Tensor,
    raw_g: torch.Tensor,
    beta: torch.Tensor,
    output_gate: torch.Tensor,
    history: torch.Tensor,
    state: torch.Tensor,
    starts: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Use the same token boundaries and checkpoint pages as RecoverSSM Commit."""
    if binding is None or binding.conv_key is None:
        return False
    owner = binding.owner
    if owner.kernel is None:
        return False
    records = binding.records
    if owner.layout(state) != owner.kernel.layout:
        return False

    heads, tokens = owner.heads, qkv.shape[0]
    channels = VERIFY_QKV_PROJECTIONS * heads * HEAD_DIM
    rows = owner.window + GLM_CONV_WIDTH - 2
    if (
        history.shape != (state.shape[0], rows, channels)
        or history.stride()[1:] != (channels, 1)
        or history.stride(0) < rows * channels
        or (history.shape[0] - 1) * history.stride(0) + rows * channels > MAX_INDEX
    ):
        return False
    if (
        qkv.shape != (tokens, channels)
        or qkv.stride(1) != 1
        or qkv.stride(0) < channels
        or output_gate.shape != (tokens, heads, HEAD_DIM)
        or not output_gate.is_contiguous()
        or any(t.device != owner.device or t.dtype != torch.bfloat16 for t in (qkv, history, output_gate))
    ):
        return False
    a_log = binding.a_log.reshape(-1)
    if not owner._eligible_records(
        tokens,
        raw_g,
        beta,
        a_log,
        binding.dt_bias,
        records.correction,
        records.key_gate,
        starts,
        indices,
        out,
        records.decay_cache,
        records.normalized_key_cache,
    ):
        return False
    executor = owner.kernel.executor(binding.conv_key)
    if executor is None:
        return False
    batch = indices.shape[0]
    total_rows = (state.shape[0] - 1) * owner.kernel.layout.state_row_stride + heads * HEAD_DIM
    executor(
        qkv,
        binding.conv_weight,
        history,
        raw_g,
        beta,
        a_log,
        binding.dt_bias.view(heads, HEAD_DIM),
        state.as_strided((total_rows, HEAD_DIM), (HEAD_DIM, 1)),
        records.correction[:batch],
        records.key_gate[:batch],
        out,
        records.decay_cache[:batch],
        records.normalized_key_cache[:batch],
        starts,
        indices,
        output_gate,
        binding.norm_weight,
        binding.lower_bound or 0.0,
        NULL_BLOCK_ID,
    )
    return True


def _launch_kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    out: torch.Tensor | None,
    decay_cache: torch.Tensor | None = None,
    normalized_key_cache: torch.Tensor | None = None,
    *,
    owner: KDAParallelVerify,
) -> torch.Tensor | None:
    """Launch TileLang Verify, or return None for the caller to fall back.

    Unsupported inputs and capture-time specialization misses leave the
    checkpoint and per-layer records untouched. Scratch belongs to the worker.
    """
    if owner.window != spec_query_len:
        return None
    return owner(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        correction_cache,
        kg_cache,
        query_start_loc,
        state_indices,
        out,
        decay_cache,
        normalized_key_cache,
    )


def prepare_kda_verify(record_sets: Iterable["AscendKDARecords"]) -> None:
    """Reserve output for selected KDA layers before memory profiling.

    The correction tensor owns the prepared object for its lifetime. Runtime
    only reads this private attribute; tensor values and layout are unchanged.
    """
    if not is_ascend_tilelang_available():
        return
    for records in record_sets:
        correction = records.correction
        capacity, heads, window, dim = correction.shape
        if (
            window not in SUPPORTED_VERIFY_WINDOWS
            or dim != HEAD_DIM
            or not 0 < heads <= MAX_VERIFY_HEADS
            or correction.dtype != torch.float32
            or records.key_gate.dtype != torch.bfloat16
            or records.decay_cache.dtype != torch.float32
            or records.normalized_key_cache.dtype != torch.float32
        ):
            continue
        if prepared_verify(correction) is None:
            setattr(
                correction,
                VERIFY_OWNER_ATTRIBUTE,
                KDAParallelVerify(capacity, heads, window, correction.device),
            )


def register_kda_verify(bindings: Iterable[tuple[VerifyBinding, torch.Tensor]], *, warmup: bool = True) -> None:
    """Bind final KV layouts and register keys in the worker's active window."""
    kernels: dict[VerifyLayout, VerifyKernel] = {}
    commits: dict[CommitLayout, CommitKernel] = {}
    for binding, state in bindings:
        binding.commit = None
        owner = binding.owner
        owner.bind(state, kernels)
        if owner.kernel is None:
            logger.warning_once("TileLang KDA Verify checkpoint layout is unsupported; using the existing verifier.")
            continue
        cores = int(torch.npu.get_device_properties(owner.device).vector_core_num)
        layout = CommitLayout(owner.heads, cores, owner.capacity, state.shape[0], owner.window)
        if layout not in commits:
            commits[layout] = CommitKernel(layout)
            if warmup:
                commits[layout].register_warmup((layout,))
        binding.commit = commits[layout]
        if warmup:
            owner.register_warmup(binding.lower_bound is not None, binding.conv_key)


def kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    *,
    out: torch.Tensor | None = None,
    decay_cache: torch.Tensor,
    normalized_key_cache: torch.Tensor,
    chunked_workspace: "KDAChunkedVerifyWorkspace | None" = None,
) -> torch.Tensor:
    """Verify with the prepared worker backend or the Triton fallback.

    Worker setup attaches private Python metadata to the correction tensor;
    no addresses or process-global registry are used. Views/clones without
    this binding use the existing verifier. A default output is borrowed
    until the next Verify in this workspace execution slot.
    """
    arguments = (
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        correction_cache,
        kg_cache,
        query_start_loc,
        state_indices,
        spec_query_len,
    )
    owner = getattr(correction_cache, VERIFY_OWNER_ATTRIBUTE, None)
    if owner is not None:
        result = _launch_kda_recoverssm_verify(
            *arguments,
            out=out,
            decay_cache=decay_cache,
            normalized_key_cache=normalized_key_cache,
            owner=owner,
        )
        if result is not None:
            return result
    return _fallback_verify(
        *arguments,
        out=out,
        decay_cache=decay_cache,
        normalized_key_cache=normalized_key_cache,
        chunked_workspace=chunked_workspace,
    )


def _make_kda_verify_kernel(
    window_size: int,
    num_heads: int,
    state_row_stride: int,
    use_lower_bound: bool,
    num_cube_cores: int,
    norm_eps: float | None = None,
):
    import tilelang.ascend.language as T
    from tilelang.layout.ascend import make_ascend_compact_nz_layout

    @T.macro
    def _fill(dst, value):
        count = 1
        for dim in dst.shape:
            count *= dim
        flat = T.reshape(dst, (count,))
        with T.SimtVF(threads=SIMT_THREADS):
            for i in T.Parallel(count):
                flat[i] = T.Cast(dst.dtype, value)

    fused = norm_eps is not None
    eps = norm_eps or 0.0
    channels = VERIFY_QKV_PROJECTIONS * num_heads * HEAD_DIM
    past = GLM_CONV_WIDTH - 1
    input_rows = window_size + past
    history_rows = input_rows - 1

    @T.macro
    def _load_window(x, weight, history, gate, output_gate, page, start, length, head, raw, w, g, z, slot):
        T.ascend_wait_flag("MTE3_MTE2", slot)
        if length != window_size:
            # The Vector fill must also wait for the last history store from this slot.
            T.ascend_set_flag("MTE2_V", 5)
            T.ascend_wait_flag("MTE2_V", 5)
            with T.SimdVF():
                zero = T.simd.vcvt(T.simd.vdup(T.float32(0), "float32"), "bfloat16")
                for i in T.serial(window_size * 2):
                    row = i // 2
                    offset = (i % 2) * 64
                    for group in T.Unroll(VERIFY_QKV_PROJECTIONS):
                        T.simd.vsts(raw[group, past + row, offset], zero, dist="PK_B32", extent=64)
                    T.simd.vsts(g[row, offset], zero, dist="PK_B32", extent=64)
                    T.simd.vsts(z[row, offset], zero, dist="PK_B32", extent=64)
            T.ascend_set_flag("V_MTE2", 5)
            T.ascend_wait_flag("V_MTE2", 5)
        for group in T.Unroll(VERIFY_QKV_PROJECTIONS):
            channel = (group * num_heads + head) * HEAD_DIM
            T.copy(weight[:, channel : channel + HEAD_DIM], w[group, :, :])
            T.copy(history[page, 0:past, channel : channel + HEAD_DIM], raw[group, 0:past, :])
        if length > 0:
            rows = T.min(length, window_size)
            for group in T.Unroll(VERIFY_QKV_PROJECTIONS):
                channel = (group * num_heads + head) * HEAD_DIM
                T.copy(x[start : start + rows, channel : channel + HEAD_DIM], raw[group, past : past + rows, :])
            T.copy(gate[0, start : start + rows, head, :], g[0:rows, :])
            T.copy(output_gate[start : start + rows, head, :], z[0:rows, :])

    @T.macro
    def _advance_history(history, raw, page, head, length, slot):
        # Commit will select three rows from the unactivated window after sampling.
        T.ascend_set_flag("V_MTE3", 5)
        T.ascend_wait_flag("V_MTE3", 5)
        if length > 0:
            rows = T.min(length + past - 1, history_rows)
            for group in T.Unroll(VERIFY_QKV_PROJECTIONS):
                channel = (group * num_heads + head) * HEAD_DIM
                T.copy(raw[group, 1 : rows + 1, :], history[page, 0:rows, channel : channel + HEAD_DIM])
        T.ascend_set_flag("MTE3_MTE2", slot)

    @T.macro
    def _gate_denominator(dst, src):
        with T.SimdVF():
            one = T.simd.vdup(T.float32(1), "float32")
            for t in T.Unroll(window_size):
                for half in T.unroll(2, explicit=True):
                    g = T.simd.vcvt(T.simd.vld(src[t, half * 64], dist="UNPK_B16"), "float32")
                    denom = T.simd.vadd(one, T.simd.vexp(T.simd.vneg(g), precision="ftz_true"))
                    T.simd.vsts(dst[t, half * 64], denom)

    @T.macro
    def _shortconv(raw, w, dst, grp):
        with T.SimdVF():
            one = T.simd.vdup(T.float32(1), "float32")
            for j in T.Unroll(2):
                weights = T.simd.alloc_local((GLM_CONV_WIDTH,), "float32")
                for t in T.Unroll(GLM_CONV_WIDTH):
                    weights[t] = T.simd.vcvt(T.simd.vld(w[grp, t, j * 64], dist="UNPK_B16"), "float32")
                samples = T.simd.alloc_local((input_rows,), "float32")
                for r in T.Unroll(input_rows):
                    samples[r] = T.simd.vcvt(T.simd.vld(raw[grp, r, j * 64], dist="UNPK_B16"), "float32")
                for i in T.Unroll(window_size):
                    acc = T.simd.alloc_local((1,), "float32")
                    acc[0] = T.simd.vmul(samples[i], weights[0])
                    for u in T.Unroll(past):
                        T.simd.vmula(acc[0], samples[i + u + 1], weights[u + 1])
                    den = T.simd.vadd(one, T.simd.vexp(T.simd.vneg(acc[0]), precision="ftz_true"))
                    x = T.simd.vcvt(T.simd.vdiv(acc[0], den, precision="ftz_true"), "bfloat16")
                    T.simd.vsts(dst[i, j * 64], x, dist="PK_B32", extent=64)

    q_scale = HEAD_DIM**-0.5
    q_numerator = 1.0

    @T.macro
    def _pack_records(keys, packed):
        with T.SimdVF():
            for t in T.unroll(window_size, explicit=True):
                T.simd.vsts(packed[t, 0], T.simd.vld(keys[t, 0]), dist="NORM_B16")

    @T.macro
    def _preprocess(exp_a, head, lower_bound, q, k, q_hat, k_hat, gate, bias, decay, probes):
        with T.SimdVF():
            first = T.simd.pset(32, "PAT_VL1")
            one = T.simd.vdup(1.0, "float32")
            neg_a = T.simd.vmuls(T.simd.vld(exp_a[head], dist="BRC_B32"), -1.0)
            dt = T.simd.alloc_local((2,), "float32")
            prefix = T.simd.alloc_local((2,), "float32")
            q_vec = T.simd.alloc_local((2,), "float32")
            k_vec = T.simd.alloc_local((2,), "float32")
            for half in T.unroll(2, explicit=True):
                prefix[half] = one
                dt[half] = T.simd.vld(bias[0, half * 64])
            for t in T.serial(window_size):
                for half in T.unroll(2, explicit=True):
                    q_vec[half] = T.simd.vld(q[t, half * 64])
                    k_vec[half] = T.simd.vld(k[t, half * 64])
                # GLM reduces each half separately and scales Q after normalizing.
                qs = T.simd.vadd(
                    T.simd.vcadd(T.simd.vmul(q_vec[0], q_vec[0])),
                    T.simd.vcadd(T.simd.vmul(q_vec[1], q_vec[1])),
                    first,
                )
                ks = T.simd.vadd(
                    T.simd.vcadd(T.simd.vmul(k_vec[0], k_vec[0])),
                    T.simd.vcadd(T.simd.vmul(k_vec[1], k_vec[1])),
                    first,
                )
                q_safe = T.simd.vsel(one, qs, T.simd.vcmps(qs, 0.0, first, "eq"))
                k_safe = T.simd.vsel(one, ks, T.simd.vcmps(ks, 0.0, first, "eq"))
                q_norm = T.simd.vsqrt(q_safe, first, precision="ftz_true")
                k_norm = T.simd.vsqrt(k_safe, first, precision="ftz_true")
                inv_q = T.simd.vdupv(
                    T.simd.vdiv(T.simd.vdup(q_numerator, "float32"), q_norm, first, precision="ftz_true")
                )
                inv_k = T.simd.vdupv(T.simd.vdiv(one, k_norm, first, precision="ftz_true"))
                for half in T.unroll(2, explicit=True):
                    col = half * 64
                    q_unit = T.simd.vmul(q_vec[half], inv_q)
                    q_scaled = T.simd.vmuls(q_unit, q_scale)
                    k_unit = T.simd.vmul(k_vec[half], inv_k)
                    T.simd.vsts(q_hat[t, col], q_scaled)
                    T.simd.vsts(k_hat[t, col], k_unit)
                    x = T.simd.vadd(T.simd.vld(gate[t, col]), dt[half])
                    if use_lower_bound:
                        denominator = T.simd.vadds(T.simd.vexp(T.simd.vmul(x, neg_a), precision="ftz_true"), 1.0)
                        log_d = T.simd.vdiv(T.simd.vdup(lower_bound, "float32"), denominator, precision="ftz_true")
                    else:
                        tail = T.simd.vexp(T.simd.vmuls(T.simd.vabs(x), -1.0), precision="ftz_true")
                        softplus = T.simd.vadd(
                            T.simd.vmaxs(x, 0.0), T.simd.vln(T.simd.vadds(tail, 1.0), precision="ftz_true")
                        )
                        log_d = T.simd.vmul(softplus, neg_a)
                    step_decay = T.simd.vexp(log_d, precision="ftz_true")
                    T.simd.vsts(decay[t, col], step_decay)
                    prefix[half] = T.simd.vmul(prefix[half], step_decay)
                    T.simd.vsts(probes[t, col], T.simd.vmul(k_unit, prefix[half]))
                    T.simd.vsts(probes[window_size + t, col], T.simd.vmul(q_scaled, prefix[half]))

    @T.macro
    def _gram(decay, keys, queries, akk, aqk, diag):
        for half in T.unroll(2, explicit=True):
            with T.SimdVF():
                one = T.simd.pset(32, "PAT_VL1")
                d = T.simd.alloc_local((window_size,), "float32")
                k = T.simd.alloc_local((window_size,), "float32")
                product = T.simd.alloc_local((1,), "float32")
                for t in T.unroll(window_size, explicit=True):
                    d[t] = T.simd.vld(decay[t, half * 64])
                    k[t] = T.simd.vld(keys[t, half * 64])
                for t in T.unroll(window_size, explicit=True):
                    q = T.simd.vld(queries[t, half * 64])
                    diagonal = T.simd.vcadd(T.simd.vmul(q, k[t]))
                    T.simd.vsts(diag[half * 8 + t], diagonal, one, "ONEPT_B32", extent=1)
                    product[0] = d[t]
                    # Reverse time order preserves the rounding of each interval product.
                    for j in T.unroll(window_size - 1, explicit=True):
                        s = window_size - 2 - j
                        if s < t:
                            if s + 1 < t:
                                product[0] = T.simd.vmul(product[0], d[s + 1])
                            weighted = T.simd.vmul(k[s], product[0])
                            off = half * 32 + t * (t - 1) // 2 + s
                            kk = T.simd.vcadd(T.simd.vmul(k[t], weighted))
                            qk = T.simd.vcadd(T.simd.vmul(q, weighted))
                            T.simd.vsts(akk[off], kk, one, "ONEPT_B32", extent=1)
                            T.simd.vsts(aqk[off], qk, one, "ONEPT_B32", extent=1)

    @T.macro
    def _solve(akk, aqk, diag, beta, head, values, projections, corrections, outputs, gate_denom, norm_weight):
        # Each dot product has one partial sum per 64-column half. Broadcast
        # their sum directly from UB instead of reading it on the Scalar pipe.
        with T.SimdVF():
            c = T.simd.alloc_local((window_size, 2), "float32")
            out = T.simd.alloc_local((2,), "float32")
            for t in T.unroll(window_size, explicit=True):
                for half in T.unroll(2, explicit=True):
                    c[t, half] = T.simd.vld(projections[t, half * 64])
                    out[half] = T.simd.vld(projections[window_size + t, half * 64])
                for j in T.unroll(window_size, explicit=True):
                    if j < t:
                        offset = t * (t - 1) // 2 + j
                        kk = T.simd.vadd(
                            T.simd.vld(akk[offset], dist="BRC_B32"), T.simd.vld(akk[32 + offset], dist="BRC_B32")
                        )
                        qk = T.simd.vadd(
                            T.simd.vld(aqk[offset], dist="BRC_B32"), T.simd.vld(aqk[32 + offset], dist="BRC_B32")
                        )
                        for half in T.unroll(2, explicit=True):
                            T.simd.vmula(c[t, half], c[j, half], kk)
                            T.simd.vmula(out[half], c[j, half], qk)
                scale = T.simd.vld(beta[t, head], dist="BRC_B32")
                diagonal = T.simd.vadd(T.simd.vld(diag[t], dist="BRC_B32"), T.simd.vld(diag[8 + t], dist="BRC_B32"))
                for half in T.unroll(2, explicit=True):
                    value = T.simd.vld(values[t, half * 64])
                    c[t, half] = T.simd.vmul(T.simd.vsub(value, c[t, half]), scale)
                    T.simd.vmula(out[half], c[t, half], diagonal)
                    T.simd.vsts(corrections[t, half * 64], c[t, half])
                    if not fused:
                        T.simd.vsts(outputs[t, half * 64], out[half])
                if fused:
                    # Match the split A5 kernel's BF16 input, pairwise sum and final division.
                    out[0] = T.simd.vcvt(T.simd.vcvt(out[0], "bfloat16"), "float32")
                    out[1] = T.simd.vcvt(T.simd.vcvt(out[1], "bfloat16"), "float32")
                    squares = T.simd.vadd(T.simd.vmul(out[0], out[0]), T.simd.vmul(out[1], out[1]))
                    variance = T.simd.vmuls(T.simd.vdupv(T.simd.vcadd(squares)), T.float32(1.0 / HEAD_DIM))
                    rms = T.simd.vsqrt(T.simd.vadds(variance, T.float32(eps)), precision="ftz_true")
                    inv = T.simd.vdiv(T.simd.vdup(T.float32(1), "float32"), rms, precision="ftz_true")
                    weight0 = T.simd.vcvt(T.simd.vld(norm_weight[0], dist="UNPK_B16"), "float32")
                    normalized0 = T.simd.vmul(T.simd.vmul(out[0], inv), weight0)
                    y0 = T.simd.vdiv(normalized0, T.simd.vld(gate_denom[t, 0]), precision="ftz_true")
                    T.simd.vsts(outputs[t, 0], T.simd.vcvt(y0, "bfloat16"), dist="PK_B32", extent=64)
                    weight1 = T.simd.vcvt(T.simd.vld(norm_weight[64], dist="UNPK_B16"), "float32")
                    normalized1 = T.simd.vmul(T.simd.vmul(out[1], inv), weight1)
                    y1 = T.simd.vdiv(normalized1, T.simd.vld(gate_denom[t, 64]), precision="ftz_true")
                    T.simd.vsts(outputs[t, 64], T.simd.vcvt(y1, "bfloat16"), dist="PK_B32", extent=64)

    @T.macro
    def _cast(dst, src, count):
        dst_flat = T.reshape(dst, (count,))
        src_flat = T.reshape(src, (count,))
        if count % 64 == 0:
            with T.SimdVF():
                for i in T.serial(count // 64):
                    if dst.dtype == "float32":
                        value = T.simd.vld(src_flat[i * 64], dist="UNPK_B16")
                        T.simd.vsts(dst_flat[i * 64], T.simd.vcvt(value, "float32"))
                    else:
                        value = T.simd.vld(src_flat[i * 64])
                        T.simd.vsts(dst_flat[i * 64], T.simd.vcvt(value, "bfloat16"), dist="PK_B32")
        else:
            with T.SimtVF(threads=SIMT_THREADS):
                for i in T.Parallel(count):
                    dst_flat[i] = T.Cast(dst.dtype, src_flat[i])

    @T.macro
    def _exp(dst, src):
        with T.SimtVF(threads=SIMT_THREADS):
            for i in T.Parallel(src.shape[0]):
                dst[i] = T.exp(src[i])

    @T.macro
    def _sigmoid(dst, src):
        count = src.shape[0] * src.shape[1]
        dst_flat = T.reshape(dst, (count,))
        src_flat = T.reshape(src, (count,))
        if count % 64 == 0:
            with T.SimdVF():
                one = T.simd.vdup(1.0, T.float32)
                for i in T.serial(count // 64):
                    value = T.simd.vld(src_flat[i * 64])
                    exp = T.simd.vexp(T.simd.vmuls(value, -1.0))
                    T.simd.vsts(dst_flat[i * 64], T.simd.vdiv(one, T.simd.vadds(exp, 1.0)))
        else:
            with T.SimtVF(threads=SIMT_THREADS):
                for i in T.Parallel(count):
                    dst_flat[i] = 1 / (1 + T.exp(-src_flat[i]))

    @T.macro
    def _store_record(src, dst, request, head, length):
        if length == window_size:
            T.copy(src, dst[request, head, 0:window_size, 0:HEAD_DIM])
        else:
            for t in T.serial(window_size):
                if t < length:
                    T.copy(src[t, 0:HEAD_DIM], dst[request, head, t, 0:HEAD_DIM])

    @T.macro
    def _load_state(checkpoint, first, state_tile, slot):
        T.copy(checkpoint[first : first + HEAD_DIM, 0:HEAD_DIM], state_tile, l2_cache_ctrl="NOTALLOC_KEEP")
        T.ascend_set_flag("MTE2_MTE1", slot)

    assert window_size in SUPPORTED_VERIFY_WINDOWS and num_heads > 0 and state_row_stride >= num_heads * HEAD_DIM
    state_total_rows = T.dynamic("state_total_rows")
    batch_size = T.dynamic("batch_size")
    total_tasks = batch_size * num_heads
    pairs_total = (total_tasks + 1) // 2
    # Launch only nonempty cores because each core prefetches its first pair.
    # With fewer pairs than cores the quotient is zero and each active core
    # gets one remainder pair. Keep both divisions by the static core count.
    actual_aic = num_cube_cores if num_heads >= 2 * num_cube_cores else T.min(num_cube_cores, pairs_total)
    base_pairs = pairs_total // num_cube_cores
    rem_pairs = pairs_total % num_cube_cores
    # Odd head counts require a runtime tail guard for odd batches.
    even_tasks = num_heads % 2 == 0
    skip_empty_pairs = even_tasks
    scalar_pitch = (num_heads + BETA_ALIGNMENT - 1) // BETA_ALIGNMENT * BETA_ALIGNMENT
    total_tokens = T.dynamic("total_tokens")
    index_stride = T.dynamic("index_stride")
    qkv_token_stride = T.dynamic("qkv_token_stride")
    qkv_shape = (1, total_tokens, num_heads, HEAD_DIM)
    qkv_strides = (total_tokens * qkv_token_stride, qkv_token_stride, HEAD_DIM, 1)
    gate_token_stride = T.dynamic("gate_token_stride")
    # GLM uses a merged projection in pure decode and gathered rows in mixed batches.
    beta_stride = T.dynamic("beta_stride")

    @T.macro
    def _load_qkv(q_ptr, k_ptr, v_ptr, raw_gate_ptr, start, length, head, qb, kb, vb, gb):
        if length == window_size:
            T.copy(q_ptr[0, start : start + window_size, head, 0:HEAD_DIM], qb)
            T.copy(k_ptr[0, start : start + window_size, head, 0:HEAD_DIM], kb)
            T.copy(v_ptr[0, start : start + window_size, head, 0:HEAD_DIM], vb)
            T.copy(raw_gate_ptr[0, start : start + window_size, head, 0:HEAD_DIM], gb)
        else:
            _fill(qb, 0)
            _fill(kb, 0)
            _fill(vb, 0)
            _fill(gb, 0)
            T.ascend_set_flag("V_MTE2", 5)
            T.ascend_wait_flag("V_MTE2", 5)
            for t in T.serial(window_size):
                if t < length:
                    T.copy(q_ptr[0, start + t, head, 0:HEAD_DIM], qb[t, 0:HEAD_DIM])
                    T.copy(k_ptr[0, start + t, head, 0:HEAD_DIM], kb[t, 0:HEAD_DIM])
                    T.copy(v_ptr[0, start + t, head, 0:HEAD_DIM], vb[t, 0:HEAD_DIM])
                    T.copy(raw_gate_ptr[0, start + t, head, 0:HEAD_DIM], gb[t, 0:HEAD_DIM])

    @T.macro
    def _verify(
        q_ptr,
        k_ptr,
        v_ptr,
        raw_gate_ptr,
        raw_beta_ptr,
        a_log_ptr,
        dt_bias_ptr,
        checkpoint_ptr,
        correction_ptr,
        key_gate_ptr,
        out_ptr,
        decay_ptr,
        normalized_key_ptr,
        query_start_ptr,
        state_indices_ptr,
        lower_bound,
        null_block_id,
        x_ptr,
        weight_ptr,
        history_ptr,
        output_gate_ptr,
        norm_weight_ptr,
    ):
        with T.Kernel(actual_aic) as cube_id:
            # Four L1 checkpoints prefetch two pairs ahead; two slots carry P/Y.
            P_l1_0 = T.alloc_l1((PROBE_ROWS, HEAD_DIM), "float32")
            P_l1_1 = T.alloc_l1((PROBE_ROWS, HEAD_DIM), "float32")
            P_l1_2 = T.alloc_l1((PROBE_ROWS, HEAD_DIM), "float32")
            P_l1_3 = T.alloc_l1((PROBE_ROWS, HEAD_DIM), "float32")
            S_l1_0 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_1 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_2 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            S_l1_3 = T.alloc_l1((HEAD_DIM, HEAD_DIM), "float32")
            Y_l0_0 = T.alloc_l0c((PROBE_ROWS, HEAD_DIM), "float32")
            Y_l0_1 = T.alloc_l0c((PROBE_ROWS, HEAD_DIM), "float32")
            a_all_ub = T.alloc_shared((scalar_pitch,), "float32")
            a_exp_all_ub = T.alloc_shared((scalar_pitch,), "float32")
            beta_b_bf = T.alloc_shared((window_size, scalar_pitch), "bfloat16")
            beta_b_f = T.alloc_shared((window_size, scalar_pitch), "float32")
            beta_b_sig = T.alloc_shared((window_size, scalar_pitch), "float32")
            q_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            k_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            v_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            g_bf_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            dt_ub_0 = T.alloc_shared((1, HEAD_DIM), "float32")
            q_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            k_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            v_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            g_bf_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            if fused:
                raw_0 = T.alloc_shared((VERIFY_QKV_PROJECTIONS, input_rows, HEAD_DIM), "bfloat16")
                raw_1 = T.alloc_shared((VERIFY_QKV_PROJECTIONS, input_rows, HEAD_DIM), "bfloat16")
                weight_0 = T.alloc_shared((VERIFY_QKV_PROJECTIONS, GLM_CONV_WIDTH, HEAD_DIM), "bfloat16")
                weight_1 = T.alloc_shared((VERIFY_QKV_PROJECTIONS, GLM_CONV_WIDTH, HEAD_DIM), "bfloat16")
                z_0 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
                z_1 = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
                gate_0 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                gate_1 = T.alloc_shared((window_size, HEAD_DIM), "float32")
                norm_w = T.alloc_shared((HEAD_DIM,), "bfloat16")
            dt_ub_1 = T.alloc_shared((1, HEAD_DIM), "float32")
            k_out_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            o_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            zero_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            q_f = T.alloc_shared((window_size, HEAD_DIM), "float32")
            k_f = T.alloc_shared((window_size, HEAD_DIM), "float32")
            q_hat = T.alloc_shared((window_size, HEAD_DIM), "float32")
            k_hat = T.alloc_shared((window_size, HEAD_DIM), "float32")
            v_f_0 = T.alloc_shared((window_size, HEAD_DIM), "float32")
            v_f_1 = T.alloc_shared((window_size, HEAD_DIM), "float32")
            g_raw = T.alloc_shared((window_size, HEAD_DIM), "float32")
            G_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            P_ub = T.alloc_shared((PROBE_ROWS, HEAD_DIM), "float32")
            # The extra row pads the NZ stride for the UB-to-L1 transfer.
            P_nz = T.alloc_shared((PROBE_ROWS + 1, HEAD_DIM), "float32")
            T.annotate_layout({P_nz: make_ascend_compact_nz_layout(P_nz)})
            Y_ub = T.alloc_shared((PROBE_ROWS, HEAD_DIM), "float32")
            Y_ub_alt = T.alloc_shared((PROBE_ROWS, HEAD_DIM), "float32")
            c_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            o_ub = T.alloc_shared((window_size, HEAD_DIM), "float32")
            akk_0 = T.alloc_shared((64,), "float32")
            aqk_0 = T.alloc_shared((64,), "float32")
            diag_0 = T.alloc_shared((16,), "float32")
            akk_1 = T.alloc_shared((64,), "float32")
            aqk_1 = T.alloc_shared((64,), "float32")
            diag_1 = T.alloc_shared((16,), "float32")
            s_meta = T.alloc_shared((16,), "int32")
            my_pairs = base_pairs + T.if_then_else(cube_id < rem_pairs, 1, 0)
            pair_start = cube_id * base_pairs + T.min(cube_id, rem_pairs)
            with T.Cube():
                # FIX completion releases each accumulator before the next GEMM.
                T.ascend_set_flag("FIX_M", 0)
                T.ascend_set_flag("FIX_M", 1)
                pt0_0 = 2 * pair_start
                ps0_0 = state_indices_ptr[pt0_0 // num_heads]
                if ps0_0 > null_block_id:
                    r0_0 = ps0_0 * state_row_stride + pt0_0 % num_heads * HEAD_DIM
                    _load_state(checkpoint_ptr, r0_0, S_l1_0, 0)
                pt1_0 = pt0_0 + 1
                if even_tasks or pt1_0 < total_tasks:
                    ps1_0 = state_indices_ptr[pt1_0 // num_heads]
                    if ps1_0 > null_block_id:
                        r1_0 = ps1_0 * state_row_stride + pt1_0 % num_heads * HEAD_DIM
                        _load_state(checkpoint_ptr, r1_0, S_l1_1, 1)
                if my_pairs > 1:
                    pt0_1 = 2 * (pair_start + 1)
                    ps0_1 = state_indices_ptr[pt0_1 // num_heads]
                    if ps0_1 > null_block_id:
                        r0_1 = ps0_1 * state_row_stride + pt0_1 % num_heads * HEAD_DIM
                        _load_state(checkpoint_ptr, r0_1, S_l1_2, 2)
                    pt1_1 = pt0_1 + 1
                    if even_tasks or pt1_1 < total_tasks:
                        ps1_1 = state_indices_ptr[pt1_1 // num_heads]
                        if ps1_1 > null_block_id:
                            r1_1 = ps1_1 * state_row_stride + pt1_1 % num_heads * HEAD_DIM
                            _load_state(checkpoint_ptr, r1_1, S_l1_3, 3)
                for p in T.serial(my_pairs):
                    buffer_slot = p % 2
                    tid0 = 2 * (pair_start + p)
                    tid1 = tid0 + 1
                    s0 = state_indices_ptr[tid0 // num_heads]
                    valid0 = s0 > null_block_id
                    valid1 = (
                        state_indices_ptr[tid1 // num_heads] > null_block_id
                        if even_tasks
                        else T.if_then_else(
                            tid1 < total_tasks,
                            state_indices_ptr[T.min(tid1, total_tasks - 1) // num_heads] > null_block_id,
                            False,
                        )
                    )
                    # Even head pairs share a page. Null pairs have no GEMM to order the two cross-core signals.
                    if not skip_empty_pairs or valid0:
                        if buffer_slot == 0:
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE1", 0)
                        else:
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE1", 1)
                    if valid0:
                        T.ascend_wait_flag("MTE2_MTE1", 2 * buffer_slot + 0)
                        T.ascend_wait_flag("FIX_M", 0)
                        if buffer_slot == 0:
                            T.gemm(P_l1_0, S_l1_0, Y_l0_0, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(P_l1_2, S_l1_2, Y_l0_0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("MTE1_MTE2", 0)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                    if p + 2 < my_pairs:
                        ntid0 = tid0 + 4
                        ns0 = state_indices_ptr[ntid0 // num_heads]
                        if ns0 > null_block_id:
                            nr0 = ns0 * state_row_stride + ntid0 % num_heads * HEAD_DIM
                            if buffer_slot == 0:
                                _load_state(checkpoint_ptr, nr0, S_l1_0, 0)
                            else:
                                _load_state(checkpoint_ptr, nr0, S_l1_2, 2)
                    if valid0:
                        T.ascend_wait_flag("M_FIX", 0)
                        if buffer_slot == 0:
                            T.copy(Y_l0_0, Y_ub, sub_blockid=0)
                        else:
                            T.copy(Y_l0_0, Y_ub_alt, sub_blockid=0)
                        T.ascend_set_flag("FIX_M", 0)
                    if valid1:
                        T.ascend_wait_flag("MTE2_MTE1", 2 * buffer_slot + 1)
                        T.ascend_wait_flag("FIX_M", 1)
                        if buffer_slot == 0:
                            T.gemm(P_l1_1, S_l1_1, Y_l0_1, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(P_l1_3, S_l1_3, Y_l0_1, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("MTE1_MTE2", 1)
                        T.ascend_set_flag("M_FIX", 1)
                        T.ascend_wait_flag("MTE1_MTE2", 1)
                    if p + 2 < my_pairs:
                        ntid1 = tid1 + 4
                        if even_tasks or ntid1 < total_tasks:
                            ns1 = state_indices_ptr[ntid1 // num_heads]
                            if ns1 > null_block_id:
                                nr1 = ns1 * state_row_stride + ntid1 % num_heads * HEAD_DIM
                                if buffer_slot == 0:
                                    _load_state(checkpoint_ptr, nr1, S_l1_1, 1)
                                else:
                                    _load_state(checkpoint_ptr, nr1, S_l1_3, 3)
                    if valid1:
                        T.ascend_wait_flag("M_FIX", 1)
                        if buffer_slot == 0:
                            T.copy(Y_l0_1, Y_ub, sub_blockid=1)
                        else:
                            T.copy(Y_l0_1, Y_ub_alt, sub_blockid=1)
                        T.ascend_set_flag("FIX_M", 1)
                    if not skip_empty_pairs or valid0:
                        if buffer_slot == 0:
                            T.ascend_cross_core_set_flag(2, "PIPE_FIX", 2)
                        else:
                            T.ascend_cross_core_set_flag(2, "PIPE_FIX", 3)
                T.ascend_wait_flag("FIX_M", 0)
                T.ascend_wait_flag("FIX_M", 1)
            with T.Vector(2) as vector_id:
                # Keep per-layer UB state independent on the two physical AIVs.
                q_hat[0, 0] = T.float32(0.0)
                k_hat[0, 0] = T.float32(0.0)
                G_ub[0, 0] = T.float32(0.0)
                akk_0[0] = T.float32(0.0)
                aqk_0[0] = T.float32(0.0)
                diag_0[0] = T.float32(0.0)
                akk_1[0] = T.float32(0.0)
                aqk_1[0] = T.float32(0.0)
                diag_1[0] = T.float32(0.0)
                s_meta[0] = T.int32(-1)
                s_meta[1] = T.int32(0)
                s_meta[2] = T.int32(0)
                if scalar_pitch != num_heads:
                    _fill(a_all_ub, 0)
                    _fill(beta_b_bf, 0)
                    T.ascend_set_flag("V_MTE2", 5)
                    T.ascend_wait_flag("V_MTE2", 5)
                if fused:
                    T.ascend_set_flag("MTE3_MTE2", 0)
                    T.ascend_set_flag("MTE3_MTE2", 1)
                    T.copy(norm_weight_ptr, norm_w)
                T.copy(a_log_ptr[0:num_heads], a_all_ub[0:num_heads])
                T.ascend_set_flag("MTE2_V", 3)
                if 2 * window_size < PROBE_ROWS:
                    _fill(P_ub, T.float32(0.0))
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("V_MTE2", 2)
                T.ascend_set_flag("V_MTE2", 1)
                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_set_flag("MTE3_V", 1)
                T.ascend_set_flag("MTE3_V", 2)
                T.ascend_set_flag("MTE3_V", 3)
                T.ascend_set_flag("S_V", 3)
                T.ascend_set_flag("S_V", 4)
                tid_init = 2 * pair_start + vector_id
                if even_tasks or tid_init < total_tasks:
                    b_init = tid_init // num_heads
                    h_init = tid_init % num_heads
                    s_init = state_indices_ptr[b_init]
                    if s_init > null_block_id:
                        bos_init = query_start_ptr[b_init]
                        qlen_init = query_start_ptr[b_init + 1] - bos_init
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.copy(dt_bias_ptr[h_init : h_init + 1, 0:HEAD_DIM], dt_ub_0)
                        if fused:
                            _load_window(
                                x_ptr,
                                weight_ptr,
                                history_ptr,
                                raw_gate_ptr,
                                output_gate_ptr,
                                s_init,
                                bos_init,
                                qlen_init,
                                h_init,
                                raw_0,
                                weight_0,
                                g_bf_0,
                                z_0,
                                0,
                            )
                        else:
                            _load_qkv(
                                q_ptr,
                                k_ptr,
                                v_ptr,
                                raw_gate_ptr,
                                bos_init,
                                qlen_init,
                                h_init,
                                q_bf_0,
                                k_bf_0,
                                v_bf_0,
                                g_bf_0,
                            )
                        T.ascend_set_flag("MTE2_V", 0)
                        if qlen_init == window_size:
                            T.copy(
                                raw_beta_ptr[0, bos_init : bos_init + window_size, 0:num_heads],
                                beta_b_bf[:, 0:num_heads],
                            )
                        else:
                            _fill(beta_b_bf, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            for t in T.serial(window_size):
                                if t < qlen_init:
                                    T.copy(raw_beta_ptr[0, bos_init + t, 0:num_heads], beta_b_bf[t, 0:num_heads])
                        T.ascend_set_flag("MTE2_V", 4)
                        s_meta[0] = b_init
                        s_meta[2] = T.int32(1)
                T.ascend_wait_flag("MTE2_V", 3)
                _exp(a_exp_all_ub, a_all_ub)
                T.ascend_set_flag("V_S", 0)
                T.ascend_wait_flag("V_S", 0)
                for step in T.serial(my_pairs + 1):
                    if step < my_pairs:
                        cur_slot = step % 2
                        cur_tid = 2 * (pair_start + step) + vector_id
                        cur_in_bounds = True if even_tasks else cur_tid < total_tasks
                        if cur_in_bounds:
                            current_request = cur_tid // num_heads
                            current_head = cur_tid % num_heads
                            current_page = state_indices_ptr[current_request]
                            current_start = query_start_ptr[current_request]
                            current_length = query_start_ptr[current_request + 1] - current_start
                            if current_page > null_block_id:
                                if cur_slot == 0:
                                    T.ascend_wait_flag("MTE2_V", 0)
                                    if fused:
                                        _advance_history(
                                            history_ptr, raw_0, current_page, current_head, current_length, 0
                                        )
                                        _shortconv(raw_0, weight_0, q_bf_0, 0)
                                        _shortconv(raw_0, weight_0, k_bf_0, 1)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    _pack_records(k_bf_0, k_out_bf)
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_0, window_size * HEAD_DIM)
                                    _cast(k_f, k_bf_0, window_size * HEAD_DIM)
                                    T.ascend_wait_flag("S_V", 3)
                                    if not fused:
                                        _cast(v_f_0, v_bf_0, window_size * HEAD_DIM)
                                    _cast(g_raw, g_bf_0, window_size * HEAD_DIM)
                                else:
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    if fused:
                                        _advance_history(
                                            history_ptr, raw_1, current_page, current_head, current_length, 1
                                        )
                                        _shortconv(raw_1, weight_1, q_bf_1, 0)
                                        _shortconv(raw_1, weight_1, k_bf_1, 1)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    _pack_records(k_bf_1, k_out_bf)
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_1, window_size * HEAD_DIM)
                                    _cast(k_f, k_bf_1, window_size * HEAD_DIM)
                                    T.ascend_wait_flag("S_V", 4)
                                    if not fused:
                                        _cast(v_f_1, v_bf_1, window_size * HEAD_DIM)
                                    _cast(g_raw, g_bf_1, window_size * HEAD_DIM)
                                T.ascend_wait_flag("V_MTE3", 0)
                                if current_length == window_size:
                                    T.copy(
                                        k_out_bf, key_gate_ptr[current_request, current_head, 0:window_size, 0:HEAD_DIM]
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < current_length:
                                            T.copy(
                                                k_out_bf[t, 0:HEAD_DIM],
                                                key_gate_ptr[current_request, current_head, t, 0:HEAD_DIM],
                                            )
                                T.ascend_set_flag("MTE3_V", 0)
                        if step + 1 < my_pairs:
                            next_tid = cur_tid + 2
                            if even_tasks or next_tid < total_tasks:
                                next_request = next_tid // num_heads
                                next_head = next_tid % num_heads
                                next_page = state_indices_ptr[next_request]
                                if next_page > null_block_id:
                                    next_start = query_start_ptr[next_request]
                                    next_length = query_start_ptr[next_request + 1] - next_start
                                    if cur_slot == 0:
                                        T.ascend_wait_flag("V_MTE2", 2)
                                        T.copy(dt_bias_ptr[next_head : next_head + 1, 0:HEAD_DIM], dt_ub_1)
                                        if fused:
                                            _load_window(
                                                x_ptr,
                                                weight_ptr,
                                                history_ptr,
                                                raw_gate_ptr,
                                                output_gate_ptr,
                                                next_page,
                                                next_start,
                                                next_length,
                                                next_head,
                                                raw_1,
                                                weight_1,
                                                g_bf_1,
                                                z_1,
                                                1,
                                            )
                                        else:
                                            _load_qkv(
                                                q_ptr,
                                                k_ptr,
                                                v_ptr,
                                                raw_gate_ptr,
                                                next_start,
                                                next_length,
                                                next_head,
                                                q_bf_1,
                                                k_bf_1,
                                                v_bf_1,
                                                g_bf_1,
                                            )
                                        T.ascend_set_flag("MTE2_V", 2)
                                    else:
                                        T.ascend_wait_flag("V_MTE2", 0)
                                        T.copy(dt_bias_ptr[next_head : next_head + 1, 0:HEAD_DIM], dt_ub_0)
                                        if fused:
                                            _load_window(
                                                x_ptr,
                                                weight_ptr,
                                                history_ptr,
                                                raw_gate_ptr,
                                                output_gate_ptr,
                                                next_page,
                                                next_start,
                                                next_length,
                                                next_head,
                                                raw_0,
                                                weight_0,
                                                g_bf_0,
                                                z_0,
                                                0,
                                            )
                                        else:
                                            _load_qkv(
                                                q_ptr,
                                                k_ptr,
                                                v_ptr,
                                                raw_gate_ptr,
                                                next_start,
                                                next_length,
                                                next_head,
                                                q_bf_0,
                                                k_bf_0,
                                                v_bf_0,
                                                g_bf_0,
                                            )
                                        T.ascend_set_flag("MTE2_V", 0)
                        if cur_in_bounds:
                            current_request = cur_tid // num_heads
                            current_head = cur_tid % num_heads
                            current_page = state_indices_ptr[current_request]
                            current_start = query_start_ptr[current_request]
                            current_length = query_start_ptr[current_request + 1] - current_start
                            if current_page > null_block_id:
                                T.ascend_wait_flag("MTE3_V", 1)
                                T.ascend_wait_flag("MTE3_V", 3)
                                if cur_slot == 0:
                                    _preprocess(
                                        a_exp_all_ub,
                                        current_head,
                                        lower_bound,
                                        q_f,
                                        k_f,
                                        q_hat,
                                        k_hat,
                                        g_raw,
                                        dt_ub_0,
                                        G_ub,
                                        P_ub,
                                    )
                                    if not fused:
                                        T.ascend_set_flag("V_MTE2", 0)
                                else:
                                    _preprocess(
                                        a_exp_all_ub,
                                        current_head,
                                        lower_bound,
                                        q_f,
                                        k_f,
                                        q_hat,
                                        k_hat,
                                        g_raw,
                                        dt_ub_1,
                                        G_ub,
                                        P_ub,
                                    )
                                    if not fused:
                                        T.ascend_set_flag("V_MTE2", 2)
                                T.copy(P_ub, P_nz[0:PROBE_ROWS, :])
                                T.ascend_set_flag("V_MTE3", 1)
                                T.ascend_wait_flag("V_MTE3", 1)
                                if cur_slot == 0:
                                    if vector_id == 0:
                                        T.copy(P_nz[0:PROBE_ROWS, :], P_l1_0)
                                    else:
                                        T.copy(P_nz[0:PROBE_ROWS, :], P_l1_1)
                                else:
                                    if vector_id == 0:
                                        T.copy(P_nz[0:PROBE_ROWS, :], P_l1_2)
                                    else:
                                        T.copy(P_nz[0:PROBE_ROWS, :], P_l1_3)
                                T.ascend_set_flag("MTE3_V", 1)
                                if cur_slot == 0:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                else:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                if fused:
                                    if cur_slot == 0:
                                        _shortconv(raw_0, weight_0, v_bf_0, 2)
                                        _cast(v_f_0, v_bf_0, window_size * HEAD_DIM)
                                        _gate_denominator(gate_0, z_0)
                                        T.ascend_set_flag("V_MTE2", 0)
                                    else:
                                        _shortconv(raw_1, weight_1, v_bf_1, 2)
                                        _cast(v_f_1, v_bf_1, window_size * HEAD_DIM)
                                        _gate_denominator(gate_1, z_1)
                                        T.ascend_set_flag("V_MTE2", 2)
                                _store_record(G_ub, decay_ptr, current_request, current_head, current_length)
                                _store_record(k_hat, normalized_key_ptr, current_request, current_head, current_length)
                                T.ascend_set_flag("MTE3_V", 3)
                            else:
                                if not skip_empty_pairs:
                                    if cur_slot == 0:
                                        T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                    else:
                                        T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                if s_meta[1] == T.int32(0):
                                    _fill(zero_bf, 0)
                                    T.ascend_set_flag("V_MTE3", 4)
                                    T.ascend_wait_flag("V_MTE3", 4)
                                    s_meta[1] = T.int32(1)
                                if current_length == window_size:
                                    T.copy(
                                        zero_bf,
                                        out_ptr[
                                            0, current_start : current_start + window_size, current_head, 0:HEAD_DIM
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < current_length:
                                            T.copy(
                                                zero_bf[t, 0:HEAD_DIM],
                                                out_ptr[0, current_start + t, current_head, 0:HEAD_DIM],
                                            )
                        elif cur_slot == 0:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                        else:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                    if step == 0:
                        if s_meta[2] == T.int32(1):
                            T.ascend_wait_flag("MTE2_V", 4)
                            _cast(beta_b_f, beta_b_bf, window_size * scalar_pitch)
                            _sigmoid(beta_b_sig, beta_b_f)
                    if step > 0:
                        prev_p = step - 1
                        prev_slot = prev_p % 2
                        prev_tid = 2 * (pair_start + prev_p) + vector_id
                        if (
                            not skip_empty_pairs
                            or state_indices_ptr[T.min(prev_tid, total_tasks - 1) // num_heads] > null_block_id
                        ):
                            if prev_slot == 0:
                                T.ascend_cross_core_wait_flag(2, "PIPE_V", 2)
                            else:
                                T.ascend_cross_core_wait_flag(2, "PIPE_V", 3)
                        if even_tasks or prev_tid < total_tasks:
                            previous_request = prev_tid // num_heads
                            previous_head = prev_tid % num_heads
                            previous_page = state_indices_ptr[previous_request]
                            if previous_page > null_block_id:
                                previous_start = query_start_ptr[previous_request]
                                previous_length = query_start_ptr[previous_request + 1] - previous_start
                                T.ascend_wait_flag("MTE3_V", 2)
                                if prev_slot == 0:
                                    T.ascend_wait_flag("V_S", 3)
                                else:
                                    T.ascend_wait_flag("V_S", 4)
                                if s_meta[0] != previous_request:
                                    T.ascend_set_flag("V_MTE2", 4)
                                    T.ascend_wait_flag("V_MTE2", 4)
                                    if previous_length == window_size:
                                        T.copy(
                                            raw_beta_ptr[0, previous_start : previous_start + window_size, 0:num_heads],
                                            beta_b_bf[:, 0:num_heads],
                                        )
                                    else:
                                        _fill(beta_b_bf, 0)
                                        T.ascend_set_flag("V_MTE2", 5)
                                        T.ascend_wait_flag("V_MTE2", 5)
                                        for t in T.serial(window_size):
                                            if t < previous_length:
                                                T.copy(
                                                    raw_beta_ptr[0, previous_start + t, 0:num_heads],
                                                    beta_b_bf[t, 0:num_heads],
                                                )
                                    T.ascend_set_flag("MTE2_V", 4)
                                    T.ascend_wait_flag("MTE2_V", 4)
                                    _cast(beta_b_f, beta_b_bf, window_size * scalar_pitch)
                                    _sigmoid(beta_b_sig, beta_b_f)
                                    T.ascend_set_flag("V_S", 0)
                                    T.ascend_wait_flag("V_S", 0)
                                    s_meta[0] = previous_request
                                if prev_slot == 0:
                                    _solve(
                                        akk_0,
                                        aqk_0,
                                        diag_0,
                                        beta_b_sig,
                                        previous_head,
                                        v_f_0,
                                        Y_ub,
                                        c_ub,
                                        o_bf if fused else o_ub,
                                        gate_0 if fused else None,
                                        norm_w if fused else None,
                                    )
                                    T.ascend_set_flag("S_V", 3)
                                else:
                                    _solve(
                                        akk_1,
                                        aqk_1,
                                        diag_1,
                                        beta_b_sig,
                                        previous_head,
                                        v_f_1,
                                        Y_ub_alt,
                                        c_ub,
                                        o_bf if fused else o_ub,
                                        gate_1 if fused else None,
                                        norm_w if fused else None,
                                    )
                                    T.ascend_set_flag("S_V", 4)
                                T.ascend_set_flag("V_MTE3", 2)
                                if not fused:
                                    _cast(o_bf, o_ub, window_size * HEAD_DIM)
                                T.ascend_set_flag("V_MTE3", 3)
                                T.ascend_wait_flag("V_MTE3", 2)
                                if previous_length == window_size:
                                    T.copy(
                                        c_ub, correction_ptr[previous_request, previous_head, 0:window_size, 0:HEAD_DIM]
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < previous_length:
                                            T.copy(
                                                c_ub[t, 0:HEAD_DIM],
                                                correction_ptr[previous_request, previous_head, t, 0:HEAD_DIM],
                                            )
                                T.ascend_wait_flag("V_MTE3", 3)
                                if previous_length == window_size:
                                    T.copy(
                                        o_bf,
                                        out_ptr[
                                            0, previous_start : previous_start + window_size, previous_head, 0:HEAD_DIM
                                        ],
                                    )
                                else:
                                    for t in T.serial(window_size):
                                        if t < previous_length:
                                            T.copy(
                                                o_bf[t, 0:HEAD_DIM],
                                                out_ptr[0, previous_start + t, previous_head, 0:HEAD_DIM],
                                            )
                                T.ascend_set_flag("MTE3_V", 2)
                    if step < my_pairs:
                        cur_slot_g = step % 2
                        cur_tid_g = 2 * (pair_start + step) + vector_id
                        if even_tasks or cur_tid_g < total_tasks:
                            if state_indices_ptr[cur_tid_g // num_heads] > null_block_id:
                                if cur_slot_g == 0:
                                    _gram(G_ub, k_hat, q_hat, akk_0, aqk_0, diag_0)
                                    T.ascend_set_flag("V_S", 3)
                                else:
                                    _gram(G_ub, k_hat, q_hat, akk_1, aqk_1, diag_1)
                                    T.ascend_set_flag("V_S", 4)
                if fused:
                    T.ascend_wait_flag("MTE3_MTE2", 0)
                    T.ascend_wait_flag("MTE3_MTE2", 1)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("V_MTE2", 2)
                T.ascend_wait_flag("V_MTE2", 1)
                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("S_V", 3)
                T.ascend_wait_flag("S_V", 4)

    if fused:
        pages = T.dynamic("pages")
        page_stride = T.dynamic("page_stride")
        x_stride = T.dynamic("x_stride")

        @T.prim_func
        def kda_conv_verify_norm(
            x_ptr: T.StridedTensor((total_tokens, channels), (x_stride, 1), "bfloat16"),  # type: ignore[valid-type]
            weight_ptr: T.Tensor((GLM_CONV_WIDTH, channels), "bfloat16"),  # type: ignore[valid-type]
            history_ptr: T.StridedTensor((pages, history_rows, channels), (page_stride, channels, 1), "bfloat16"),  # type: ignore[valid-type]
            raw_gate_ptr: T.StridedTensor(  # type: ignore[valid-type]
                (1, total_tokens, num_heads, HEAD_DIM),
                (total_tokens * gate_token_stride, gate_token_stride, HEAD_DIM, 1),
                "bfloat16",
            ),
            raw_beta_ptr: T.StridedTensor(  # type: ignore[valid-type]
                (1, total_tokens, num_heads), (total_tokens * beta_stride, beta_stride, 1), "bfloat16"
            ),
            a_log_ptr: T.Tensor((num_heads,), "float32"),  # type: ignore[valid-type]
            dt_bias_ptr: T.Tensor((num_heads, HEAD_DIM), "float32"),  # type: ignore[valid-type]
            checkpoint_ptr: T.Tensor((state_total_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
            correction_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
            key_gate_ptr: T.Tensor((batch_size, num_heads, window_size, 2 * HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
            out_ptr: T.Tensor((1, total_tokens, num_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
            decay_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
            normalized_key_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
            query_start_ptr: T.Tensor((batch_size + 1,), "int32"),  # type: ignore[valid-type]
            state_indices_ptr: T.StridedTensor((batch_size,), (index_stride,), "int32"),  # type: ignore[valid-type]
            output_gate_ptr: T.Tensor((total_tokens, num_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
            norm_weight_ptr: T.Tensor((HEAD_DIM,), "bfloat16"),  # type: ignore[valid-type]
            lower_bound: T.float32,
            null_block_id: T.int32,
        ):
            _verify(
                None,
                None,
                None,
                raw_gate_ptr,
                raw_beta_ptr,
                a_log_ptr,
                dt_bias_ptr,
                checkpoint_ptr,
                correction_ptr,
                key_gate_ptr,
                out_ptr,
                decay_ptr,
                normalized_key_ptr,
                query_start_ptr,
                state_indices_ptr,
                lower_bound,
                null_block_id,
                x_ptr,
                weight_ptr,
                history_ptr,
                output_gate_ptr,
                norm_weight_ptr,
            )

        return kda_conv_verify_norm

    @T.prim_func
    def kda_recoverssm_verify_cube(
        q_ptr: T.StridedTensor(qkv_shape, qkv_strides, "bfloat16"),  # type: ignore[valid-type]
        k_ptr: T.StridedTensor(qkv_shape, qkv_strides, "bfloat16"),  # type: ignore[valid-type]
        v_ptr: T.StridedTensor(qkv_shape, qkv_strides, "bfloat16"),  # type: ignore[valid-type]
        raw_gate_ptr: T.StridedTensor(  # type: ignore[valid-type]
            (1, total_tokens, num_heads, HEAD_DIM),
            (total_tokens * gate_token_stride, gate_token_stride, HEAD_DIM, 1),
            "bfloat16",
        ),
        raw_beta_ptr: T.StridedTensor(  # type: ignore[valid-type]
            (1, total_tokens, num_heads), (total_tokens * beta_stride, beta_stride, 1), "bfloat16"
        ),
        a_log_ptr: T.Tensor((num_heads,), "float32"),  # type: ignore[valid-type]
        dt_bias_ptr: T.Tensor((num_heads, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        checkpoint_ptr: T.Tensor((state_total_rows, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        correction_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        key_gate_ptr: T.Tensor((batch_size, num_heads, window_size, 2 * HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        out_ptr: T.Tensor((1, total_tokens, num_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        decay_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        normalized_key_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), "float32"),  # type: ignore[valid-type]
        query_start_ptr: T.Tensor((batch_size + 1,), "int32"),  # type: ignore[valid-type]
        state_indices_ptr: T.StridedTensor((batch_size,), (index_stride,), "int32"),  # type: ignore[valid-type]
        lower_bound: T.float32,
        null_block_id: T.int32,
    ):
        _verify(
            q_ptr,
            k_ptr,
            v_ptr,
            raw_gate_ptr,
            raw_beta_ptr,
            a_log_ptr,
            dt_bias_ptr,
            checkpoint_ptr,
            correction_ptr,
            key_gate_ptr,
            out_ptr,
            decay_ptr,
            normalized_key_ptr,
            query_start_ptr,
            state_indices_ptr,
            lower_bound,
            null_block_id,
            None,
            None,
            None,
            None,
            None,
        )

    return kda_recoverssm_verify_cube
