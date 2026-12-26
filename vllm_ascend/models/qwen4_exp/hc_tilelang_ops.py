"""Compile-safe runtime-dispatch wrapper for the TileLang@Ascend HC fused kernel.

Sits behind the opaque ``qwen4_exp_ascend_hc_combine_and_mix`` custom op in
``hc_fused.py``: row-count, geometry and backend dispatch happen at execution
time, never during torch/ACL graph tracing. Importing this module does NOT
import ``tilelang``; compilation only happens in eager warmup
(``precompile()``) or lazily outside graph capture. During ACL graph capture a
missing specialization raises instead of compiling.

Semantics match Qwen4Exp ``AscendTextGatedResidual.combine_and_mix``:
    combined = bf16(residual + block * injection)                       # [M, D]
    normed   = grouped Gemma RMSNorm(combined, gamma, eps, groups=4)    # bf16
    act      = bf16(silu((normed @ w_down.T) / 4))                      # [M, L]
    injection= bf16(2 * sigmoid((normed @ w_gate.T) / 4))               # [M, 4]
    mixed    = bf16(mean_c(sigmoid(act @ w_up.T) * normed, dim=c))      # [M, H]
Returns ``(combined, mixed, injection)``.
"""

import importlib.util
import threading
from collections.abc import Sequence

import torch

import vllm_ascend.envs as envs

from .hc_tilelang_kernel import BUCKET_TILES, BUCKETS, GEOMETRIES, NUM_BLOCKS, bucket_for_rows


def _tilelang_spec_available() -> bool:
    try:
        return importlib.util.find_spec("tilelang") is not None
    except Exception:
        return False


# Zero-import-side-effect capability flag (matches vllm_ascend HAS_TILELANG).
HAS_TILELANG = _tilelang_spec_available()

_MAX_ROWS = BUCKETS[-1]


class _HCTileLangState:
    """Thread-safe caches for compiled TileLang HC kernels and workspaces."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.kernels: dict = {}
        self.workspaces: dict = {}

    def clear(self) -> None:
        with self.lock:
            self.kernels.clear()
            self.workspaces.clear()


_STATE = _HCTileLangState()


def _disabled() -> bool:
    return envs.VLLM_ASCEND_HC_TILELANG_DISABLE.lower() in ("1", "true", "yes", "on")


def _runtime_compile_allowed() -> bool:
    return envs.VLLM_ASCEND_HC_TILELANG_NO_RUNTIME_COMPILE.lower() not in ("1", "true", "yes", "on")


def _in_graph_capture() -> bool:
    if torch.compiler.is_compiling():
        return True
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    try:
        return bool(callable(is_capturing) and is_capturing())
    except Exception:
        return False


def geometry_for(dim: int, lowrank: int, hc_count: int = 4) -> str | None:
    """Return the TileLang geometry tag for (D=hc*H, L) or None."""
    if int(hc_count) != 4:
        return None
    for name, (gd, gh, gl, ghc) in GEOMETRIES.items():
        if dim == gd and lowrank == gl and gh * ghc == gd:
            return name
    return None


def kernel_spec(geometry: str, rows: int) -> dict:
    """Compile-time specialization parameters for (geometry, rows)."""
    bm = bucket_for_rows(int(rows))
    bk, bn_h = BUCKET_TILES[bm]
    return {"BM": bm, "BK": bk, "BN_H": bn_h, "num_blocks": NUM_BLOCKS}


def workspace_shapes(geometry: str, rows: int) -> tuple:
    """Padded workspace shapes required by the specialized kernel."""
    bm = bucket_for_rows(int(rows))
    d, _h, lowrank, _hc = GEOMETRIES[geometry]
    return ((bm, d), (bm, lowrank))


def can_run(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int = 4,
) -> bool:
    """Metadata-only eligibility check (no allocation, no kernel lookup)."""
    if _disabled() or not HAS_TILELANG:
        return False
    try:
        tensors = (residual, block_output, injection, w_down, w_up, w_gate, gamma)
        if not all(isinstance(t, torch.Tensor) for t in tensors):
            return False
        dev = residual.device
        if dev.type != "npu" or any(t.device != dev for t in tensors[1:]):
            return False
        if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in tensors[:-1]):
            return False
        if gamma.dtype != torch.float32 or not gamma.is_contiguous():
            return False
        if residual.ndim != 2 or block_output.ndim != 2 or injection.ndim != 2:
            return False
        rows, dim = int(residual.shape[0]), int(residual.shape[1])
        if rows <= 0 or rows > _MAX_ROWS:
            return False
        if int(hc_count) != 4 or dim % int(hc_count) != 0:
            return False
        hidden = dim // int(hc_count)
        if int(block_output.shape[0]) != rows or int(block_output.shape[1]) != hidden:
            return False
        if int(injection.shape[0]) != rows or int(injection.shape[1]) != int(hc_count):
            return False
        if w_down.ndim != 2 or w_up.ndim != 2 or w_gate.ndim != 2:
            return False
        lowrank = int(w_down.shape[0])
        if geometry_for(dim, lowrank, int(hc_count)) is None:
            return False
        if int(w_down.shape[1]) != dim:
            return False
        if int(w_up.shape[0]) != dim or int(w_up.shape[1]) != lowrank:
            return False
        if int(w_gate.shape[0]) != int(hc_count) or int(w_gate.shape[1]) != dim:
            return False
        if gamma.ndim != 1 or int(gamma.shape[0]) != dim:
            return False
        return isinstance(eps, (int, float)) and eps > 0
    except Exception:
        return False


def precompile(
    geometries: Sequence[str] | None = None,
    buckets: Sequence[int] | None = None,
    quiet: bool = False,
) -> list:
    """Compile (and disk-cache) kernels without allocating NPU memory.

    Safe to call in eager startup / warmup; compiles AscendC -> .aibin via
    bisheng only. Imports tilelang lazily.
    """
    if not HAS_TILELANG:
        raise RuntimeError("tilelang is not installed in this image")
    geometries = list(geometries) if geometries is not None else list(GEOMETRIES)
    buckets = list(buckets) if buckets is not None else list(BUCKETS)
    tags = []
    from .hc_tilelang_kernel import compile_kernel

    with _STATE.lock:
        for geom in geometries:
            if geom not in GEOMETRIES:
                raise ValueError(f"unknown geometry {geom!r}")
            for bm in buckets:
                if bm not in BUCKET_TILES:
                    raise ValueError(f"unknown bucket BM={bm}; expected one of {BUCKETS}")
                key = (geom, int(bm))
                if key not in _STATE.kernels:
                    k = compile_kernel(geom, BM=int(bm))
                    _STATE.kernels[key] = k
                    if not quiet:
                        print(f"[hc_tilelang] compiled {geom} BM={bm} ({BUCKET_TILES[bm]})")
                tags.append(f"{geom}_BM{bm}")
    return tags


def is_compiled(geometry: str, rows: int) -> bool:
    with _STATE.lock:
        return (geometry, int(bucket_for_rows(int(rows)))) in _STATE.kernels


def _get_kernel(geometry: str, bm: int, allow_compile: bool = True):
    key = (geometry, int(bm))
    with _STATE.lock:
        k = _STATE.kernels.get(key)
        if k is not None:
            return k
        if _in_graph_capture():
            raise RuntimeError(
                f"TileLang HC kernel {geometry}/BM{bm} is not warmed up before graph capture; "
                "call hc_tilelang_ops.precompile() during startup warmup"
            )
        if not allow_compile or not _runtime_compile_allowed():
            raise RuntimeError(
                f"TileLang HC kernel {geometry}/BM{bm} is not compiled and runtime compilation is disabled"
            )
        if not HAS_TILELANG:
            raise RuntimeError("tilelang is not installed in this image")
        from .hc_tilelang_kernel import compile_kernel

        k = compile_kernel(geometry, BM=int(bm))
        _STATE.kernels[key] = k
        return k


def _prepare_workspace(device: torch.device, geometry: str, bm: int):
    d, _h, lowrank, _hc = GEOMETRIES[geometry]
    # Zero-initialised padded rows stay zero across calls: valid rows are
    # overwritten by V0 each launch, padding rows never are.
    normed = torch.zeros((bm, d), dtype=torch.bfloat16, device=device)
    act = torch.zeros((bm, lowrank), dtype=torch.bfloat16, device=device)
    return normed, act


def prepare_workspaces(
    device: torch.device,
    geometries: Sequence[str] | None = None,
    buckets: Sequence[int] | None = None,
) -> None:
    """Allocate persistent padded workspaces before graph capture/profiling."""
    device = torch.device(device)
    geometries = list(geometries) if geometries is not None else list(GEOMETRIES)
    buckets = list(buckets) if buckets is not None else list(BUCKETS)
    if device.type != "npu":
        raise ValueError(f"prepare_workspaces requires an NPU device, got {device}")
    with _STATE.lock:
        for geom in geometries:
            for bm in buckets:
                key = (str(device), geom, int(bm))
                if key not in _STATE.workspaces:
                    _STATE.workspaces[key] = _prepare_workspace(device, geom, int(bm))


def get_workspaces(device: torch.device, geometry: str, rows: int):
    bm = bucket_for_rows(int(rows))
    key = (str(torch.device(device)), geometry, bm)
    with _STATE.lock:
        ws = _STATE.workspaces.get(key)
        if ws is None:
            if _in_graph_capture():
                raise RuntimeError(
                    f"TileLang HC workspace {geometry}/BM{bm} is not prepared before graph capture; "
                    "call hc_tilelang_ops.prepare_workspaces() during startup warmup"
                )
            ws = _prepare_workspace(torch.device(device), geometry, bm)
            _STATE.workspaces[key] = ws
        return ws


def clear_caches() -> None:
    _STATE.clear()


def hc_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    hc_count: int = 4,
    *,
    workspaces: tuple | None = None,
    allow_compile: bool = True,
) -> tuple:
    """Run the fused HC combine + mix kernel.

    Args:
        residual: [M, D] bf16 contiguous NPU tensor (D = 4 * H).
        block_output: [M, H] bf16 pending block output.
        injection: [M, 4] bf16 final injection weights from previous mix.
        w_down: [L, D] bf16 merged down projection.
        w_up: [D, L] bf16 up projection.
        w_gate: [4, D] bf16 injection gate weight.
        gamma: [D] fp32 grouped Gemma RMSNorm weight.
        eps: RMSNorm epsilon.
        hc_count: must be 4.
        workspaces: optional preallocated (normed [BM,D], act [BM,L]) pair.
        allow_compile: allow lazy compile outside graph capture.
    Returns:
        (combined [M,D], mixed [M,H], inject [M,4]) bf16 tensors.
    """
    if not can_run(residual, block_output, injection, w_down, w_up, w_gate, gamma, eps, hc_count):
        raise ValueError(
            "hc_combine_and_mix inputs are unsupported (expected contiguous bf16 NPU tensors, "
            "hc_count=4, rows in 1..256, geometry (D,L) in {(10240,320),(8192,256)}, gamma fp32)"
        )
    rows = int(residual.shape[0])
    dim = int(residual.shape[1])
    hidden = dim // 4
    lowrank = int(w_down.shape[0])
    geom = geometry_for(dim, lowrank, 4)
    assert geom is not None
    spec = kernel_spec(geom, rows)
    bm = spec["BM"]
    kernel = _get_kernel(geom, bm, allow_compile=allow_compile)
    if workspaces is None:
        normed, act = get_workspaces(residual.device, geom, rows)
    else:
        normed, act = workspaces
        if tuple(normed.shape) != (bm, dim) or tuple(act.shape) != (bm, lowrank):
            raise ValueError(
                f"workspaces shapes must be {(bm, dim)} and {(bm, lowrank)}, "
                f"got {tuple(normed.shape)} {tuple(act.shape)}"
            )

    combined = torch.empty((rows, dim), dtype=torch.bfloat16, device=residual.device)
    mixed = torch.empty((rows, hidden), dtype=torch.bfloat16, device=residual.device)
    inject = torch.empty((rows, 4), dtype=torch.bfloat16, device=residual.device)

    kernel(
        residual,
        block_output,
        injection,
        w_down,
        w_up,
        w_gate,
        gamma,
        combined,
        mixed,
        inject,
        normed,
        act,
        float(eps),
    )
    return combined, mixed, inject
