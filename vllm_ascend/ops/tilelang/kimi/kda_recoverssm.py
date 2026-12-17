# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang KDA RecoverSSM Verify for Kimi and GLM."""

# Evaluate PrimFunc annotations in factory scope so dynamic buffer extents
# remain available to TileLang; postponed annotations lose those local names.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.tilelang.kda_commit import WINDOW as GLM_WINDOW
from vllm_ascend.ops.tilelang.kda_commit import CommitKernel, CommitLayout
from vllm_ascend.ops.triton.kda.recoverssm import TILELANG_COMMIT_ATTRIBUTE
from vllm_ascend.ops.triton.kda.recoverssm import kda_recoverssm_verify as _fallback_verify

if TYPE_CHECKING:
    from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace

BETA_ALIGNMENT = 16  # BF16 MTE rows start on a 32-byte UB boundary.
HEAD_DIM = 128
PROBE_ROWS = 16  # A Cube projection tile holds both Q and K probes for up to eight tokens.
SIMT_THREADS = 128

VERIFY_SLOTS = 2
VERIFY_SUBCORES = 2
VERIFY_QKV_PROJECTIONS = 3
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
    beta_stride: int
    record_dtype: torch.dtype


@dataclass(frozen=True)
class VerifyCompileKey:
    """Only modes and strides that change the generated program belong here."""

    packed: bool
    index_stride: int
    gate_stride: int
    bounded: bool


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
                packed_qkv=key.packed,
                index_stride=key.index_stride,
                gate_token_stride=key.gate_stride,
                beta_stride=layout.beta_stride,
                fp32_records=layout.record_dtype == torch.float32,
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
    """Use worker scratch for ordered Verify launches in one execution slot.

    Probes and projections are temporary within a kernel, unlike the per-layer
    records read by Commit. WorkspaceManager separates ubatches and lanes;
    layers on the model execution stream can reuse its two scratch views.
    Fetch the persistent resource for every launch to select the current slot.
    Its storage is independent of other operators' growable worker scratch.
    """

    def __init__(
        self,
        capacity: int,
        heads: int,
        window: int,
        device: torch.device,
        *,
        beta_stride: int | None = None,
        record_dtype: torch.dtype = torch.bfloat16,
    ):
        self.beta_stride = heads if beta_stride is None else beta_stride
        self.record_dtype = record_dtype
        self.capacity, self.heads, self.window = capacity, heads, window
        self.device = device
        self.cube_cores = int(torch.npu.get_device_properties(self.device).cube_core_num)
        self.kernel: VerifyKernel | None = None
        # Reserve the full worker bound before memory profiling/graph capture.
        # All head counts and request capacities can share this allocation.
        if self.record_dtype != torch.float32:
            self._workspace()
        self._output_buffer()

    def _output_buffer(self) -> torch.Tensor:
        return current_workspace_manager().get_persistent_resource(
            ("ascend_kda_verify_output", self.device, self.capacity, self.heads, self.window),
            lambda: torch.empty(
                (1, self.capacity * self.window, self.heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
            ),
        )

    def output(self, value: torch.Tensor) -> torch.Tensor | None:
        """Borrow output storage until the next Verify in this execution slot.

        Callers consume the result on the model stream before the next layer.
        Workspace lanes and ubatches retain separate addresses for replay.
        """
        if (
            value.ndim != 4
            or value.shape[0] != 1
            or value.shape[2:] != (self.heads, HEAD_DIM)
            or not 0 < value.shape[1] <= self.capacity * self.window
            or value.device != self.device
            or value.dtype != torch.bfloat16
        ):
            return None
        return self._output_buffer()[:, : value.shape[1]]

    def _workspace(self) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (self.cube_cores * VERIFY_SUBCORES, VERIFY_SLOTS, PROBE_ROWS, HEAD_DIM)

        def allocate():
            probes = torch.empty(shape, dtype=torch.float32, device=self.device)
            return probes, torch.empty_like(probes)

        return current_workspace_manager().get_persistent_resource(
            ("ascend_kda_verify", self.device, self.cube_cores), allocate
        )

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
            self.beta_stride,
            self.record_dtype,
        )

    def bind(self, state: torch.Tensor, kernels: dict[VerifyLayout, VerifyKernel]) -> None:
        layout = self.layout(state)
        if layout is None:
            self.kernel = None
            return
        if layout not in kernels:
            kernels[layout] = VerifyKernel(layout)
        self.kernel = kernels[layout]

    def register_warmup(self, bounded: bool) -> None:
        if self.kernel is None:
            return
        # Convolution produces packed QKV and staged state rows have one column.
        # The window-strided view also covers eager/spec metadata variants.
        self.kernel.register_warmup(
            tuple(VerifyCompileKey(True, stride, self.heads * HEAD_DIM, bounded) for stride in (1, self.window))
        )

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
        layout = self.layout(state)
        if layout is None or not self._eligible(
            q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key
        ):
            return None
        kernel = self.kernel
        if kernel is None or kernel.layout != layout:
            if torch.npu.is_current_stream_capturing():
                return None
            self.kernel = kernel = VerifyKernel(layout)
        batch, tokens = indices.shape[0], q.shape[1]
        packed = q.stride(1) == VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM
        key = VerifyCompileKey(packed, indices.stride(0), raw_g.stride(1), lower_bound is not None)
        executor = kernel.executor(key)
        if executor is None:
            return None
        if packed:
            q = q.as_strided(
                (1, tokens, VERIFY_QKV_PROJECTIONS * self.heads, HEAD_DIM),
                (
                    tokens * VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM,
                    VERIFY_QKV_PROJECTIONS * self.heads * HEAD_DIM,
                    HEAD_DIM,
                    1,
                ),
            )
            k = v = q
        total_rows = (state.shape[0] - 1) * layout.state_row_stride + self.heads * HEAD_DIM
        state_flat = state.as_strided((total_rows, HEAD_DIM), (HEAD_DIM, 1))
        if self.record_dtype == torch.float32:
            # GLM exchanges both tensors on chip. The two unused JIT arguments share an existing buffer.
            probes = projected = a_log
        else:
            cores = min(self.cube_cores, (batch * self.heads + 1) // VERIFY_SUBCORES)
            probes, projected = self._workspace()
            probes = probes[: cores * VERIFY_SUBCORES]
            projected = projected[: cores * VERIFY_SUBCORES]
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
            probes,
            projected,
            lower_bound or 0.0,
            NULL_BLOCK_ID,
        )
        return out

    def _eligible(self, q, k, v, raw_g, beta, a_log, bias, correction, kg, starts, indices, out, decay, normalized_key):
        # Keep layout checks needed for safe kernel addressing and fallback.
        if q.ndim != 4 or q.shape[0] != 1 or indices.ndim != 1 or starts.ndim != 1:
            return False
        batch, heads, window = indices.shape[0], self.heads, self.window
        if (
            not 0 < batch <= self.capacity
            or heads != q.shape[2]
            or q.shape[-1] != HEAD_DIM
            or k.shape != q.shape
            or v.shape != q.shape
            or raw_g.shape != q.shape
            or beta.shape != (1, q.shape[1], heads)
            or starts.shape[0] != batch + 1
            or not 0 < q.shape[1] <= batch * window
            or a_log.shape != (heads,)
            or bias.numel() != heads * HEAD_DIM
            or correction.shape != (self.capacity, heads, window, HEAD_DIM)
            or kg.shape != (self.capacity, heads, window, 2 * HEAD_DIM)
            or out.shape != v.shape
        ):
            return False
        if any(t is None or t.device != self.device or t.dtype != self.record_dtype for t in (decay, normalized_key)):
            return False
        tensors = (q, k, v, raw_g, beta, kg, out)
        if any(t is None or t.device != self.device or t.dtype != torch.bfloat16 for t in tensors):
            return False
        if any(t.device != self.device or t.dtype != torch.float32 for t in (a_log, bias, correction)):
            return False
        if starts.device != self.device or indices.device != self.device:
            return False
        if any(t.stride()[2:] != (HEAD_DIM, 1) for t in (q, k, v, raw_g)):
            return False
        if starts.dtype != torch.int32 or starts.stride(0) != 1 or indices.dtype != torch.int32:
            return False
        if beta.stride()[1:] != (self.beta_stride, 1):
            return False
        if not all(t.is_contiguous() for t in (a_log, bias, correction, kg, out, decay, normalized_key)):
            return False
        if decay.shape != correction.shape or normalized_key.shape != correction.shape:
            return False
        token_stride = heads * HEAD_DIM
        if q.stride(1) == token_stride:
            return k.stride(1) == v.stride(1) == token_stride
        if (
            q.stride(1) != VERIFY_QKV_PROJECTIONS * token_stride
            or k.stride(1) != q.stride(1)
            or v.stride(1) != q.stride(1)
        ):
            return False
        storage = q.untyped_storage().data_ptr()
        return (
            k.untyped_storage().data_ptr() == storage == v.untyped_storage().data_ptr()
            and k.data_ptr() - q.data_ptr() == token_stride * q.element_size()
            and v.data_ptr() - q.data_ptr() == 2 * token_stride * q.element_size()
        )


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
    out: torch.Tensor,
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


def prepare_kda_verify(layers: Sequence[object]) -> None:
    """Reserve scratch/output for selected KDA layers before memory profiling.

    The correction tensor owns the prepared object for its lifetime. Runtime
    only reads this private attribute; tensor values and layout are unchanged.
    """
    if not (HAS_TILELANG and is_950() and find_spec("tilelang.ascend") is not None):
        return
    for layer in layers:
        records = getattr(layer, "recoverssm_records", None)
        if records is None:
            continue
        correction = records.correction
        capacity, heads, window, dim = correction.shape
        beta_stride = getattr(layer, "recoverssm_beta_stride", None)
        is_glm = beta_stride is not None
        supported_windows = (GLM_WINDOW,) if is_glm else (4, 8)
        record_dtype = torch.float32 if is_glm else torch.bfloat16
        if (
            correction.dtype != torch.float32
            or records.key_gate.dtype != torch.bfloat16
            or dim != HEAD_DIM
            or not 0 < heads <= MAX_VERIFY_HEADS
            or window not in supported_windows
        ):
            continue
        if getattr(correction, VERIFY_OWNER_ATTRIBUTE, None) is None:
            setattr(
                correction,
                VERIFY_OWNER_ATTRIBUTE,
                KDAParallelVerify(
                    capacity, heads, window, correction.device, beta_stride=beta_stride, record_dtype=record_dtype
                ),
            )


def register_kda_verify(layers: Mapping[str, Any], *, warmup: bool = True) -> None:
    """Bind final KV layouts and register keys in the worker's active window."""
    kernels: dict[VerifyLayout, VerifyKernel] = {}
    commits: dict[CommitLayout, CommitKernel] = {}
    for layer in layers.values():
        correction = getattr(getattr(layer, "recoverssm_records", None), "correction", None)
        owner = getattr(correction, VERIFY_OWNER_ATTRIBUTE, None)
        if owner is None:
            continue
        cache = getattr(layer, "kv_cache", None)
        if not isinstance(cache, (tuple, list)) or len(cache) != 2:
            raise RuntimeError("TileLang KDA Verify requires KV binding before registration.")
        owner.bind(cache[1], kernels)
        if owner.kernel is None:
            logger.warning_once("TileLang KDA Verify checkpoint layout is unsupported; using the existing verifier.")
            continue
        if warmup:
            owner.register_warmup(layer.gate_lower_bound is not None)
        if owner.record_dtype == torch.float32:
            cores = int(torch.npu.get_device_properties(owner.device).vector_core_num)
            layout = CommitLayout(owner.heads, cores, owner.capacity, cache[1].shape[0])
            if layout not in commits:
                commits[layout] = CommitKernel(layout)
                if warmup:
                    commits[layout].register_warmup((1, owner.window))
            setattr(correction, TILELANG_COMMIT_ATTRIBUTE, commits[layout])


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
        if out is None:
            out = owner.output(v)
        if out is not None:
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


def _make_record_pack_source(window_size: int) -> str:
    lines = [
        "{",
        "  __ubuf__ bfloat16_t* kp = (__ubuf__ bfloat16_t*)k_bf.data();",
        "  __ubuf__ bfloat16_t* kop = (__ubuf__ bfloat16_t*)k_out_bf.data();",
        "  __VEC_SCOPE__ {",
        "    auto pg16 = pset_b16(PAT_ALL);",
        "    pto::RegTensor<bfloat16_t> vk;",
    ]
    for t in range(window_size):
        lines.append(f"    vlds(vk, kp, {t * 128}, NORM);")
        lines.append(f"    vsts(vk, kop, {t * 128}, NORM_B16, pg16);")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_preprocess_source(window_size: int, use_lower_bound: bool) -> str:
    """Zero-V2S fused Q/K L2-norm + dt_bias + Gate + step decay d_t + cumprod expG + P_ub.
    Stores ALL d_0..d_{T-1} = exp(gate[0..T-1]) into G_ub[0..T-1] (ready for both Gram
    and optional PR #1 `decay_cache`), and normalized_k into k_hat (ready for `normalized_key_cache`).
    """
    # Normalize all tokens before Cube consumes their decayed Q/K probes.
    lines = [
        "{",
        "  __ubuf__ float* sap = (__ubuf__ float*)s_args.data();",
        "  float neg_a_val = -sap[0];",
    ]
    if use_lower_bound:
        lines.append("  float lb_val = sap[1];")
    lines.extend(
        [
            "  __ubuf__ float* qfp = (__ubuf__ float*)q_f.data();",
            "  __ubuf__ float* kfp = (__ubuf__ float*)k_f.data();",
            "  __ubuf__ float* qhp = (__ubuf__ float*)q_hat.data();",
            "  __ubuf__ float* khp = (__ubuf__ float*)k_hat.data();",
            "  __ubuf__ float* grp = (__ubuf__ float*)g_raw.data();",
            "  __ubuf__ float* dtp = (__ubuf__ float*)dt_ub.data();",
            "  __ubuf__ float* dp = (__ubuf__ float*)G_ub.data();",
            "  __ubuf__ float* Pp = (__ubuf__ float*)P_ub.data();",
            "  __VEC_SCOPE__ {",
            "    auto pg32 = pset_b32(PAT_ALL);",
            "    uint32_t one = 1;",
            "    auto pg1 = pto::CreatePredicate<float>(one);",
            "    pto::RegTensor<float> vdt0, vdt1, vexpG0, vexpG1, vone, vscale;",
            "    pto::RegTensor<float> vq0, vq1, vk0, vk1, vt0, vt1, vrq, vrk, vsq, vsk;",
            "    pto::RegTensor<float> vg0, vg1, va0, va1, vd0, vd1;",
        ]
    )
    if use_lower_bound:
        lines.append("    pto::RegTensor<float> vlb;")
        lines.append("    vdup(vlb, lb_val, pg32, MODE_ZEROING);")
    else:
        lines.append("    pto::RegTensor<float> vr0, vr1;")
    lines.extend(
        [
            "    vdup(vone, 1.0f, pg1, MODE_ZEROING);",
            "    vdup(vscale, 0.08838834764831845f, pg1, MODE_ZEROING);",
            "    vlds(vdt0, dtp, 0, NORM);",
            "    vlds(vdt1, dtp, 64, NORM);",
        ]
    )
    for t in range(window_size):
        off0 = t * 128
        off1 = off0 + 64
        pq0 = (window_size + t) * 128
        pq1 = pq0 + 64
        lines.append(f"    vlds(vq0, qfp, {off0}, NORM);")
        lines.append(f"    vlds(vq1, qfp, {off1}, NORM);")
        lines.append(f"    vlds(vk0, kfp, {off0}, NORM);")
        lines.append(f"    vlds(vk1, kfp, {off1}, NORM);")
        lines.append("    vmul(vt0, vq0, vq0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vq1, vq1, pg32, MODE_ZEROING);")
        lines.append("    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vcadd(vrq, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt0, vk0, vk0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vk1, vk1, pg32, MODE_ZEROING);")
        lines.append("    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vcadd(vrk, vt0, pg32, MODE_ZEROING);")
        if t == 0:
            lines.append("    vector_bool zero_q, zero_k;")
        lines.append("    vcmps_eq(zero_q, vrq, 0.0f, pg1);")
        lines.append("    vcmps_eq(zero_k, vrk, 0.0f, pg1);")
        lines.append("    vsel(vrq, vone, vrq, zero_q);")
        lines.append("    vsel(vrk, vone, vrk, zero_k);")
        lines.append("    vsqrt(vsq, vrq, pg1, MODE_ZEROING);")
        lines.append("    vsqrt(vsk, vrk, pg1, MODE_ZEROING);")
        lines.append("    vdiv(vrq, vscale, vsq, pg1);")
        lines.append("    vdiv(vrk, vone, vsk, pg1);")
        lines.append("    vdup(vt0, vrq, pg32, POS_LOWEST, MODE_ZEROING);")
        lines.append("    vdup(vt1, vrk, pg32, POS_LOWEST, MODE_ZEROING);")
        lines.append("    vmul(vq0, vq0, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vq1, vq1, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vk0, vk0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vmul(vk1, vk1, vt1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vq0, qhp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vq1, qhp, {off1}, NORM_B32, pg32);")
        lines.append(f"    vsts(vk0, khp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vk1, khp, {off1}, NORM_B32, pg32);")
        lines.append(f"    vlds(vg0, grp, {off0}, NORM);")
        lines.append(f"    vlds(vg1, grp, {off1}, NORM);")
        lines.append("    vadd(vg0, vg0, vdt0, pg32, MODE_ZEROING);")
        lines.append("    vadd(vg1, vg1, vdt1, pg32, MODE_ZEROING);")
        if use_lower_bound:
            lines.append("    vmuls(va0, vg0, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, vg1, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vexp(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vexp(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vadds(va0, va0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vadds(va1, va1, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vdiv(va0, vlb, va0, pg32, MODE_ZEROING);")
            lines.append("    vdiv(va1, vlb, va1, pg32, MODE_ZEROING);")
        else:
            lines.append("    vabs(va0, vg0, pg32);")
            lines.append("    vabs(va1, vg1, pg32);")
            lines.append("    vmuls(va0, va0, -1.0f, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, va1, -1.0f, pg32, MODE_ZEROING);")
            lines.append("    vexp(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vexp(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vadds(va0, va0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vadds(va1, va1, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vln(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vln(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vmaxs(vr0, vg0, 0.0f, pg32, MODE_ZEROING);")
            lines.append("    vmaxs(vr1, vg1, 0.0f, pg32, MODE_ZEROING);")
            lines.append("    vadd(va0, vr0, va0, pg32, MODE_ZEROING);")
            lines.append("    vadd(va1, vr1, va1, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va0, va0, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, va1, neg_a_val, pg32, MODE_ZEROING);")
        lines.append("    vexp(vd0, va0, pg32, MODE_ZEROING);")
        lines.append("    vexp(vd1, va1, pg32, MODE_ZEROING);")
        # Store decay[t] = exp(gate[t]) for ALL t=0..T-1 (t=0 needed for decay_cache!)
        lines.append(f"    vsts(vd0, dp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vd1, dp, {off1}, NORM_B32, pg32);")
        if t == 0:
            lines.append("    vmuls(vexpG0, vd0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vmuls(vexpG1, vd1, 1.0f, pg32, MODE_ZEROING);")
        else:
            lines.append("    vmul(vexpG0, vexpG0, vd0, pg32, MODE_ZEROING);")
            lines.append("    vmul(vexpG1, vexpG1, vd1, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt0, vk0, vexpG0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vk1, vexpG1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vt0, Pp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vt1, Pp, {off1}, NORM_B32, pg32);")
        lines.append("    vmul(vt0, vq0, vexpG0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vq1, vexpG1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vt0, Pp, {pq0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vt1, Pp, {pq1}, NORM_B32, pg32);")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_gram_source(window_size: int) -> str:
    """Zero-vexp register-resident intra-window Gram via backward step-decay products."""
    lines = [
        "{",
        "  __ubuf__ float* dp = (__ubuf__ float*)G_ub.data();",
        "  __ubuf__ float* khp = (__ubuf__ float*)k_hat.data();",
        "  __ubuf__ float* qhp = (__ubuf__ float*)q_hat.data();",
        "  __ubuf__ float* akkp = (__ubuf__ float*)akk.data();",
        "  __ubuf__ float* aqkp = (__ubuf__ float*)aqk.data();",
        "  __ubuf__ float* dqp = (__ubuf__ float*)diag.data();",
    ]
    for half_idx, h_off in enumerate((0, 64)):
        pair_base = half_idx * 32
        diag_base = half_idx * 8
        lines.append("  __VEC_SCOPE__ {")
        lines.append("    auto pg32 = pset_b32(PAT_ALL);")
        lines.append("    uint32_t one = 1;")
        lines.append("    auto pg1 = pto::CreatePredicate<float>(one);")
        d_decls = ", ".join(f"vd{t}" for t in range(1, window_size))
        k_decls = ", ".join(f"vk{t}" for t in range(window_size))
        lines.append(f"    pto::RegTensor<float> {d_decls};")
        lines.append(f"    pto::RegTensor<float> {k_decls};")
        lines.append("    pto::RegTensor<float> vqt, vdec, vksd, vkk, vqk, vr1, vr2;")
        for t in range(1, window_size):
            lines.append(f"    vlds(vd{t}, dp, {t * 128 + h_off}, NORM);")
        for t in range(window_size):
            lines.append(f"    vlds(vk{t}, khp, {t * 128 + h_off}, NORM);")
        for t in range(window_size):
            lines.append(f"    vlds(vqt, qhp, {t * 128 + h_off}, NORM);")
            lines.append(f"    vmul(vqk, vqt, vk{t}, pg32, MODE_ZEROING);")
            lines.append("    vcadd(vr1, vqk, pg32, MODE_ZEROING);")
            lines.append(f"    vsts(vr1, dqp, {diag_base + t}, ONEPT_B32, pg1);")
            base_t = t * (t - 1) // 2
            for s in range(t - 1, -1, -1):
                idx = base_t + s
                if s == t - 1:
                    lines.append(f"    vmul(vksd, vk{s}, vd{t}, pg32, MODE_ZEROING);")
                    if t > 1:
                        lines.append(f"    vmuls(vdec, vd{t}, 1.0f, pg32, MODE_ZEROING);")
                else:
                    lines.append(f"    vmul(vdec, vdec, vd{s + 1}, pg32, MODE_ZEROING);")
                    lines.append(f"    vmul(vksd, vk{s}, vdec, pg32, MODE_ZEROING);")
                lines.append(f"    vmul(vkk, vk{t}, vksd, pg32, MODE_ZEROING);")
                lines.append("    vmul(vqk, vqt, vksd, pg32, MODE_ZEROING);")
                lines.append("    vcadd(vr1, vkk, pg32, MODE_ZEROING);")
                lines.append("    vcadd(vr2, vqk, pg32, MODE_ZEROING);")
                lines.append(f"    vsts(vr1, akkp, {pair_base + idx}, ONEPT_B32, pg1);")
                lines.append(f"    vsts(vr2, aqkp, {pair_base + idx}, ONEPT_B32, pg1);")
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _make_correction_solve_source(window_size: int) -> str:
    n_pairs = window_size * (window_size - 1) // 2
    lines = [
        "{",
        "  __ubuf__ float* akkp = (__ubuf__ float*)akk.data();",
        "  __ubuf__ float* aqkp = (__ubuf__ float*)aqk.data();",
        "  __ubuf__ float* dqp = (__ubuf__ float*)diag.data();",
        "  __ubuf__ float* bp = (__ubuf__ float*)beta_cur.data();",
        f"  float akk_s[{n_pairs}], aqk_s[{n_pairs}], dq_s[{window_size}], b_s[{window_size}];",
        "#pragma unroll",
        f"  for (int i = 0; i < {n_pairs}; ++i) {{ "
        "akk_s[i] = -(akkp[i] + akkp[32 + i]); aqk_s[i] = aqkp[i] + aqkp[32 + i]; }",
        "#pragma unroll",
        f"  for (int t = 0; t < {window_size}; ++t) {{ dq_s[t] = dqp[t] + dqp[8 + t]; b_s[t] = bp[t]; }}",
        "  __ubuf__ float* vfp = (__ubuf__ float*)v_f.data();",
        "  __ubuf__ float* yp = (__ubuf__ float*)Y_ub.data();",
        "  __ubuf__ float* cp = (__ubuf__ float*)c_ub.data();",
        "  __ubuf__ float* op = (__ubuf__ float*)o_ub.data();",
    ]
    c_decls = ", ".join(f"vc{t}" for t in range(window_size))
    for h_off in (0, 64):
        lines.append("  __VEC_SCOPE__ {")
        lines.append("    auto pg32 = pset_b32(PAT_ALL);")
        lines.append(f"    pto::RegTensor<float> {c_decls};")
        lines.append("    pto::RegTensor<float> vv, vp, vo;")
        base = 0
        for t in range(window_size):
            off = t * 128 + h_off
            y_q_off = (window_size + t) * 128 + h_off
            lines.append(f"    vlds(vv, vfp, {off}, NORM);")
            lines.append(f"    vlds(vp, yp, {off}, NORM);")
            lines.append(f"    vsub(vc{t}, vv, vp, pg32, MODE_ZEROING);")
            for s in range(t):
                lines.append(f"    vaxpy(vc{t}, vc{s}, akk_s[{base + s}], pg32);")
            lines.append(f"    vmuls(vc{t}, vc{t}, b_s[{t}], pg32, MODE_ZEROING);")
            lines.append(f"    vsts(vc{t}, cp, {off}, NORM_B32, pg32);")
            lines.append(f"    vlds(vo, yp, {y_q_off}, NORM);")
            for s in range(t):
                lines.append(f"    vaxpy(vo, vc{s}, aqk_s[{base + s}], pg32);")
            lines.append(f"    vaxpy(vo, vc{t}, dq_s[{t}], pg32);")
            lines.append(f"    vsts(vo, op, {off}, NORM_B32, pg32);")
            base += t
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _source_function(name, code, parameters):
    native = (
        code.replace(".data()", "")
        .replace("pto::RegTensor<float>", "vector_f32")
        .replace("pto::RegTensor<bfloat16_t>", "vector_bf16")
        .replace("pto::CreatePredicate<float>(one)", "pset_b32(PAT_VL1)")
    )
    args = ", ".join("__ubuf__ " + dtype + "* " + name for name, dtype in parameters)
    return "__aicore__ inline void " + name + "(" + args + ") {\n" + native + "\n}\n"


def _make_kda_verify_kernel(
    window_size: int,
    num_heads: int,
    state_row_stride: int,
    use_lower_bound: bool,
    num_cube_cores: int,
    packed_qkv: bool = False,
    index_stride: int = 1,
    gate_token_stride: int = 0,
    beta_stride: int = 0,
    fp32_records: bool = False,
):
    import tilelang.ascend.language as T
    from tilelang.layout.ascend import make_ascend_compact_nz_layout

    @T.macro
    def _solve(akk, aqk, diag, beta, head, values, projections, corrections, outputs):
        # Each dot product has one partial sum per 64-column half. Broadcast
        # their sum directly from UB instead of reading it on the Scalar pipe.
        with T.SimdVF():
            c = T.simd.alloc_local((window_size, 2), "float32")
            out = T.simd.alloc_local((2,), "float32")
            for t in T.unroll(window_size, explicit=True):
                for half in T.unroll(2, explicit=True):
                    value = T.simd.vld(values[t, half * 64])
                    projected = T.simd.vld(projections[t, half * 64])
                    c[t, half] = T.simd.vsub(value, projected)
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
                        negative_kk = T.simd.vmuls(kk, -1.0)
                        for half in T.unroll(2, explicit=True):
                            T.simd.vmula(c[t, half], c[j, half], negative_kk)
                            T.simd.vmula(out[half], c[j, half], qk)
                scale = T.simd.vld(beta[t, head], dist="BRC_B32")
                diagonal = T.simd.vadd(T.simd.vld(diag[t], dist="BRC_B32"), T.simd.vld(diag[8 + t], dist="BRC_B32"))
                for half in T.unroll(2, explicit=True):
                    c[t, half] = T.simd.vmul(c[t, half], scale)
                    T.simd.vmula(out[half], c[t, half], diagonal)
                    T.simd.vsts(corrections[t, half * 64], c[t, half])
                    T.simd.vsts(outputs[t, half * 64], out[half])

    @T.macro
    def _cast(dst, src, count):
        dst_flat = T.reshape(dst, (count,))
        src_flat = T.reshape(src, (count,))
        if fp32_records and count % 64 == 0:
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
    def _fill(dst, value):
        count = 1
        for dim in dst.shape:
            count *= dim
        flat = T.reshape(dst, (count,))
        with T.SimtVF(threads=SIMT_THREADS):
            for i in T.Parallel(count):
                flat[i] = T.Cast(dst.dtype, value)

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

    projection_pipe = "PIPE_V" if fp32_records else "PIPE_MTE2"
    probe_pipe = "PIPE_MTE1" if fp32_records else "PIPE_MTE2"

    @T.macro
    def _load_state(checkpoint, first, state_tile, slot):
        if fp32_records:
            # Release each head as soon as its DMA completes. Waiting behind
            # the next pair of prefetches serializes MTE1 with MTE2.
            T.copy(checkpoint[first : first + HEAD_DIM, 0:HEAD_DIM], state_tile, l2_cache_ctrl="NOTALLOC_KEEP")
            T.ascend_set_flag("MTE2_MTE1", slot)
        else:
            T.copy(checkpoint[first : first + HEAD_DIM, 0:HEAD_DIM], state_tile)

    beta_stride = beta_stride or num_heads
    record_dtype = "float32" if fp32_records else "bfloat16"
    assert window_size in (4, GLM_WINDOW, 8) and num_heads > 0 and state_row_stride >= num_heads * HEAD_DIM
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
    skip_empty_pairs = fp32_records and even_tasks
    scalar_pitch = (num_heads + BETA_ALIGNMENT - 1) // BETA_ALIGNMENT * BETA_ALIGNMENT
    qkv_heads = 3 * num_heads if packed_qkv else num_heads
    k_head_off = num_heads if packed_qkv else 0
    v_head_off = 2 * num_heads if packed_qkv else 0
    PACK_SOURCE = _make_record_pack_source(window_size)
    PREPROCESS_SOURCE = _make_preprocess_source(window_size, use_lower_bound)
    GRAM_SOURCE = _make_gram_source(window_size)
    source = ""
    gate_token_stride = gate_token_stride or num_heads * HEAD_DIM
    source = source + _source_function(
        "kda_pack_records",
        PACK_SOURCE,
        [("k_bf", "bfloat16_t"), ("k_out_bf", "bfloat16_t")],
    )
    source = source + _source_function(
        "kda_preprocess",
        PREPROCESS_SOURCE,
        [
            ("s_args", "float"),
            ("q_f", "float"),
            ("k_f", "float"),
            ("q_hat", "float"),
            ("k_hat", "float"),
            ("g_raw", "float"),
            ("dt_ub", "float"),
            ("G_ub", "float"),
            ("P_ub", "float"),
        ],
    )
    source = source + _source_function(
        "kda_gram",
        GRAM_SOURCE,
        [
            ("G_ub", "float"),
            ("k_hat", "float"),
            ("q_hat", "float"),
            ("akk", "float"),
            ("aqk", "float"),
            ("diag", "float"),
        ],
    )
    if not fp32_records:
        source = source + _source_function(
            "kda_solve",
            _make_correction_solve_source(window_size),
            [
                ("akk", "float"),
                ("aqk", "float"),
                ("diag", "float"),
                ("beta_cur", "float"),
                ("v_f", "float"),
                ("Y_ub", "float"),
                ("c_ub", "float"),
                ("o_ub", "float"),
            ],
        )
    total_tokens = T.dynamic("total_tokens")
    scratch_shape = (num_heads,) if fp32_records else (actual_aic * 2, 2, PROBE_ROWS, HEAD_DIM)

    @T.prim_func
    def kda_recoverssm_verify_cube(
        q_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        k_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
        v_ptr: T.Tensor((1, total_tokens, qkv_heads, HEAD_DIM), "bfloat16"),  # type: ignore[valid-type]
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
        decay_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), record_dtype),  # type: ignore[valid-type]
        normalized_key_ptr: T.Tensor((batch_size, num_heads, window_size, HEAD_DIM), record_dtype),  # type: ignore[valid-type]
        query_start_ptr: T.Tensor((batch_size + 1,), "int32"),  # type: ignore[valid-type]
        state_indices_ptr: T.StridedTensor((batch_size,), (index_stride,), "int32"),  # type: ignore[valid-type]
        probe_workspace_ptr: T.Tensor(scratch_shape, "float32"),  # type: ignore[valid-type]
        projection_workspace_ptr: T.Tensor(scratch_shape, "float32"),  # type: ignore[valid-type]
        lower_bound: T.float32,
        null_block_id: T.int32,
    ):
        with T.Kernel(actual_aic) as cube_id:
            # Four L1 checkpoints prefetch two pairs ahead; two slots carry P/Y.
            T.import_source(source)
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
            beta_cur = T.alloc_shared((16,), "float32")
            decay_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            key_bf = T.alloc_shared((window_size, HEAD_DIM), "bfloat16")
            s_args = T.alloc_shared((16,), "float32")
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
                            T.ascend_cross_core_wait_flag(2, probe_pipe, 0)
                        else:
                            T.ascend_cross_core_wait_flag(2, probe_pipe, 1)
                    if not fp32_records and valid0:
                        T.copy(probe_workspace_ptr[cube_id * 2, buffer_slot, 0:PROBE_ROWS, 0:HEAD_DIM], P_l1_0)
                        T.ascend_set_flag("MTE2_MTE1", 0)
                    if not fp32_records and valid1:
                        T.copy(probe_workspace_ptr[cube_id * 2 + 1, buffer_slot, 0:PROBE_ROWS, 0:HEAD_DIM], P_l1_1)
                        T.ascend_set_flag("MTE2_MTE1", 1)
                    if valid0:
                        T.ascend_wait_flag("MTE2_MTE1", 2 * buffer_slot + 0 if fp32_records else 0)
                        T.ascend_wait_flag("FIX_M", 0)
                        if buffer_slot == 0:
                            T.gemm(P_l1_0, S_l1_0, Y_l0_0, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(
                                P_l1_2 if fp32_records else P_l1_0, S_l1_2, Y_l0_0, transpose_B=True, clear_accum=True
                            )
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
                        if fp32_records:
                            if buffer_slot == 0:
                                T.copy(Y_l0_0, Y_ub, sub_blockid=0)
                            else:
                                T.copy(Y_l0_0, Y_ub_alt, sub_blockid=0)
                        else:
                            T.copy(Y_l0_0, projection_workspace_ptr[cube_id * 2, buffer_slot, 0:PROBE_ROWS, 0:HEAD_DIM])
                        T.ascend_set_flag("FIX_M", 0)
                    if valid1:
                        T.ascend_wait_flag("MTE2_MTE1", 2 * buffer_slot + 1 if fp32_records else 1)
                        T.ascend_wait_flag("FIX_M", 1)
                        if buffer_slot == 0:
                            T.gemm(P_l1_1, S_l1_1, Y_l0_1, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(
                                P_l1_3 if fp32_records else P_l1_1, S_l1_3, Y_l0_1, transpose_B=True, clear_accum=True
                            )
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
                        if fp32_records:
                            if buffer_slot == 0:
                                T.copy(Y_l0_1, Y_ub, sub_blockid=1)
                            else:
                                T.copy(Y_l0_1, Y_ub_alt, sub_blockid=1)
                        else:
                            T.copy(
                                Y_l0_1, projection_workspace_ptr[cube_id * 2 + 1, buffer_slot, 0:PROBE_ROWS, 0:HEAD_DIM]
                            )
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
                if use_lower_bound:
                    s_args[1] = lower_bound
                else:
                    s_args[1] = T.float32(0.0)
                s_meta[0] = T.int32(-1)
                s_meta[1] = T.int32(0)
                s_meta[2] = T.int32(0)
                if scalar_pitch != num_heads:
                    _fill(a_all_ub, 0)
                    _fill(beta_b_bf, 0)
                    T.ascend_set_flag("V_MTE2", 5)
                    T.ascend_wait_flag("V_MTE2", 5)
                T.copy(a_log_ptr[0:num_heads], a_all_ub[0:num_heads])
                T.ascend_set_flag("MTE2_V", 3)
                if window_size < 8:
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
                        if qlen_init == window_size:
                            T.copy(q_ptr[0, bos_init : bos_init + window_size, h_init, 0:HEAD_DIM], q_bf_0)
                            T.copy(k_ptr[0, bos_init : bos_init + window_size, h_init + k_head_off, 0:HEAD_DIM], k_bf_0)
                            T.copy(v_ptr[0, bos_init : bos_init + window_size, h_init + v_head_off, 0:HEAD_DIM], v_bf_0)
                            T.copy(raw_gate_ptr[0, bos_init : bos_init + window_size, h_init, 0:HEAD_DIM], g_bf_0)
                        else:
                            _fill(q_bf_0, 0)
                            _fill(k_bf_0, 0)
                            _fill(v_bf_0, 0)
                            _fill(g_bf_0, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            for t in T.serial(window_size):
                                if t < qlen_init:
                                    T.copy(q_ptr[0, bos_init + t, h_init, 0:HEAD_DIM], q_bf_0[t, 0:HEAD_DIM])
                                    T.copy(
                                        k_ptr[0, bos_init + t, h_init + k_head_off, 0:HEAD_DIM], k_bf_0[t, 0:HEAD_DIM]
                                    )
                                    T.copy(
                                        v_ptr[0, bos_init + t, h_init + v_head_off, 0:HEAD_DIM], v_bf_0[t, 0:HEAD_DIM]
                                    )
                                    T.copy(raw_gate_ptr[0, bos_init + t, h_init, 0:HEAD_DIM], g_bf_0[t, 0:HEAD_DIM])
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
                                s_args[0] = a_exp_all_ub[current_head]
                                if cur_slot == 0:
                                    T.ascend_wait_flag("MTE2_V", 0)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_pack_records",
                                            T.access_ptr(k_bf_0, "rw"),
                                            T.access_ptr(k_out_bf, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_0, window_size * HEAD_DIM)
                                    _cast(k_f, k_bf_0, window_size * HEAD_DIM)
                                    T.ascend_wait_flag("S_V", 3)
                                    _cast(v_f_0, v_bf_0, window_size * HEAD_DIM)
                                    _cast(g_raw, g_bf_0, window_size * HEAD_DIM)
                                else:
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_pack_records",
                                            T.access_ptr(k_bf_1, "rw"),
                                            T.access_ptr(k_out_bf, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_1, window_size * HEAD_DIM)
                                    _cast(k_f, k_bf_1, window_size * HEAD_DIM)
                                    T.ascend_wait_flag("S_V", 4)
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
                                        if next_length == window_size:
                                            T.copy(
                                                q_ptr[0, next_start : next_start + window_size, next_head, 0:HEAD_DIM],
                                                q_bf_1,
                                            )
                                            T.copy(
                                                k_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + k_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                k_bf_1,
                                            )
                                            T.copy(
                                                v_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + v_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                v_bf_1,
                                            )
                                            T.copy(
                                                raw_gate_ptr[
                                                    0, next_start : next_start + window_size, next_head, 0:HEAD_DIM
                                                ],
                                                g_bf_1,
                                            )
                                        else:
                                            _fill(q_bf_1, 0)
                                            _fill(k_bf_1, 0)
                                            _fill(v_bf_1, 0)
                                            _fill(g_bf_1, 0)
                                            T.ascend_set_flag("V_MTE2", 5)
                                            T.ascend_wait_flag("V_MTE2", 5)
                                            for t in T.serial(window_size):
                                                if t < next_length:
                                                    T.copy(
                                                        q_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        q_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        k_ptr[0, next_start + t, next_head + k_head_off, 0:HEAD_DIM],
                                                        k_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        v_ptr[0, next_start + t, next_head + v_head_off, 0:HEAD_DIM],
                                                        v_bf_1[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        raw_gate_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        g_bf_1[t, 0:HEAD_DIM],
                                                    )
                                        T.ascend_set_flag("MTE2_V", 2)
                                    else:
                                        T.ascend_wait_flag("V_MTE2", 0)
                                        T.copy(dt_bias_ptr[next_head : next_head + 1, 0:HEAD_DIM], dt_ub_0)
                                        if next_length == window_size:
                                            T.copy(
                                                q_ptr[0, next_start : next_start + window_size, next_head, 0:HEAD_DIM],
                                                q_bf_0,
                                            )
                                            T.copy(
                                                k_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + k_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                k_bf_0,
                                            )
                                            T.copy(
                                                v_ptr[
                                                    0,
                                                    next_start : next_start + window_size,
                                                    next_head + v_head_off,
                                                    0:HEAD_DIM,
                                                ],
                                                v_bf_0,
                                            )
                                            T.copy(
                                                raw_gate_ptr[
                                                    0, next_start : next_start + window_size, next_head, 0:HEAD_DIM
                                                ],
                                                g_bf_0,
                                            )
                                        else:
                                            _fill(q_bf_0, 0)
                                            _fill(k_bf_0, 0)
                                            _fill(v_bf_0, 0)
                                            _fill(g_bf_0, 0)
                                            T.ascend_set_flag("V_MTE2", 5)
                                            T.ascend_wait_flag("V_MTE2", 5)
                                            for t in T.serial(window_size):
                                                if t < next_length:
                                                    T.copy(
                                                        q_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        q_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        k_ptr[0, next_start + t, next_head + k_head_off, 0:HEAD_DIM],
                                                        k_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        v_ptr[0, next_start + t, next_head + v_head_off, 0:HEAD_DIM],
                                                        v_bf_0[t, 0:HEAD_DIM],
                                                    )
                                                    T.copy(
                                                        raw_gate_ptr[0, next_start + t, next_head, 0:HEAD_DIM],
                                                        g_bf_0[t, 0:HEAD_DIM],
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
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_preprocess",
                                            T.access_ptr(s_args, "rw"),
                                            T.access_ptr(q_f, "rw"),
                                            T.access_ptr(k_f, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(g_raw, "rw"),
                                            T.access_ptr(dt_ub_0, "rw"),
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(P_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE2", 0)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_preprocess",
                                            T.access_ptr(s_args, "rw"),
                                            T.access_ptr(q_f, "rw"),
                                            T.access_ptr(k_f, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(g_raw, "rw"),
                                            T.access_ptr(dt_ub_1, "rw"),
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(P_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE2", 2)
                                if fp32_records:
                                    T.copy(P_ub, P_nz[0:PROBE_ROWS, :])
                                T.ascend_set_flag("V_MTE3", 1)
                                T.ascend_wait_flag("V_MTE3", 1)
                                if fp32_records:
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
                                else:
                                    T.copy(
                                        P_ub,
                                        probe_workspace_ptr[
                                            cube_id * 2 + vector_id, cur_slot, 0:PROBE_ROWS, 0:HEAD_DIM
                                        ],
                                    )
                                T.ascend_set_flag("MTE3_V", 1)
                                if cur_slot == 0:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                else:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                if fp32_records:
                                    _store_record(G_ub, decay_ptr, current_request, current_head, current_length)
                                    _store_record(
                                        k_hat, normalized_key_ptr, current_request, current_head, current_length
                                    )
                                else:
                                    _cast(decay_bf, G_ub, window_size * HEAD_DIM)
                                    T.ascend_set_flag("V_MTE3", 6)
                                    T.ascend_wait_flag("V_MTE3", 6)
                                    _store_record(decay_bf, decay_ptr, current_request, current_head, current_length)
                                    _cast(key_bf, k_hat, window_size * HEAD_DIM)
                                    T.ascend_set_flag("V_MTE3", 6)
                                    T.ascend_wait_flag("V_MTE3", 6)
                                    _store_record(
                                        key_bf, normalized_key_ptr, current_request, current_head, current_length
                                    )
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
                                T.ascend_cross_core_wait_flag(2, projection_pipe, 2)
                            else:
                                T.ascend_cross_core_wait_flag(2, projection_pipe, 3)
                        if even_tasks or prev_tid < total_tasks:
                            previous_request = prev_tid // num_heads
                            previous_head = prev_tid % num_heads
                            previous_page = state_indices_ptr[previous_request]
                            if previous_page > null_block_id:
                                previous_start = query_start_ptr[previous_request]
                                previous_length = query_start_ptr[previous_request + 1] - previous_start
                                if not fp32_records:
                                    T.ascend_wait_flag("V_MTE2", 1)
                                    T.copy(
                                        projection_workspace_ptr[
                                            cube_id * 2 + vector_id, prev_slot, 0:PROBE_ROWS, 0:HEAD_DIM
                                        ],
                                        Y_ub,
                                    )
                                    T.ascend_set_flag("MTE2_V", 1)
                                    T.ascend_wait_flag("MTE2_V", 1)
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
                                if fp32_records:
                                    if prev_slot == 0:
                                        _solve(akk_0, aqk_0, diag_0, beta_b_sig, previous_head, v_f_0, Y_ub, c_ub, o_ub)
                                        T.ascend_set_flag("S_V", 3)
                                    else:
                                        _solve(
                                            akk_1, aqk_1, diag_1, beta_b_sig, previous_head, v_f_1, Y_ub_alt, c_ub, o_ub
                                        )
                                        T.ascend_set_flag("S_V", 4)
                                else:
                                    for t in T.serial(window_size):
                                        if t < previous_length:
                                            beta_cur[t] = beta_b_sig[t, previous_head]
                                        else:
                                            beta_cur[t] = T.float32(0.0)
                                    if prev_slot == 0:
                                        T.evaluate(
                                            T.call_extern(
                                                "handle",
                                                "kda_solve",
                                                T.access_ptr(akk_0, "rw"),
                                                T.access_ptr(aqk_0, "rw"),
                                                T.access_ptr(diag_0, "rw"),
                                                T.access_ptr(beta_cur, "rw"),
                                                T.access_ptr(v_f_0, "rw"),
                                                T.access_ptr(Y_ub, "rw"),
                                                T.access_ptr(c_ub, "rw"),
                                                T.access_ptr(o_ub, "rw"),
                                            )
                                        )
                                        T.ascend_set_flag("S_V", 3)
                                    else:
                                        T.evaluate(
                                            T.call_extern(
                                                "handle",
                                                "kda_solve",
                                                T.access_ptr(akk_1, "rw"),
                                                T.access_ptr(aqk_1, "rw"),
                                                T.access_ptr(diag_1, "rw"),
                                                T.access_ptr(beta_cur, "rw"),
                                                T.access_ptr(v_f_1, "rw"),
                                                T.access_ptr(Y_ub, "rw"),
                                                T.access_ptr(c_ub, "rw"),
                                                T.access_ptr(o_ub, "rw"),
                                            )
                                        )
                                        T.ascend_set_flag("S_V", 4)
                                    T.ascend_set_flag("V_MTE2", 1)
                                T.ascend_set_flag("V_MTE3", 2)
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
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_gram",
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(akk_0, "rw"),
                                            T.access_ptr(aqk_0, "rw"),
                                            T.access_ptr(diag_0, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_S", 3)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_gram",
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(akk_1, "rw"),
                                            T.access_ptr(aqk_1, "rw"),
                                            T.access_ptr(diag_1, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_S", 4)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("V_MTE2", 2)
                T.ascend_wait_flag("V_MTE2", 1)
                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("S_V", 3)
                T.ascend_wait_flag("S_V", 4)

    return kda_recoverssm_verify_cube
