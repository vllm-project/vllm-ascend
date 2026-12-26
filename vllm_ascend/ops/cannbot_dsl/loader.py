# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Immutable, source-keyed A5 libraries. Keep the compiler off the stock path."""

import hashlib
import importlib
import logging
import os
import tempfile
from functools import cache
from pathlib import Path

from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend import envs

logger = logging.getLogger(__name__)
_ROOT = Path("/mnt/share/t00886357/dsv4.1_tree")
HC_OP = "hc_post_collapse_rmsnorm_mxquant"
KV_OP = "kv_norm_partial_rope"
OPS = {
    KV_OP: (512,),
    HC_OP: (5120,),
    "clipped_swiglu_bf16": (2304,),
    "clipped_swiglu_mxquant": (2304,),
    "rmsnorm_mxquant": (5120, 1280, 1536, 512),
}


def cache_dir():
    if path := envs.VLLM_ASCEND_CBD_CACHE_DIR:
        return Path(path).expanduser()
    if _ROOT.is_dir():
        return _ROOT / "redrsi_hotswap/cache/cbd_dso"
    return Path.home() / ".cache/vllm_ascend/cbd_dso"


def _module(op):
    return op if op in (HC_OP, KV_OP, "rmsnorm_mxquant") else "clipped_swiglu_mxquant"


@cache
def artifact_path(op: str, width: int) -> Path:
    if width not in OPS[op]:
        raise ValueError((op, width))
    key = f"bf16_h{width}_a5"
    digest = hashlib.sha256(f"cannbot_dsl=0.8.2:{op}:{key}:block32:alg0".encode())
    for module in ("simd", _module(op)):
        digest.update(Path(__file__).with_name(module + ".py").read_text(encoding="utf-8").encode())
    return cache_dir() / f"{op}_{key}_{digest.hexdigest()[:8]}.so"


def _meta(path):
    return Path(str(path) + ".meta.json")


def _ready(path):
    return path.is_file() and _meta(path).is_file()


def build(op, width, verify, *, verify_existing=True):
    """Validate in private storage, then publish the DSO last as the commit point."""
    import fcntl

    import cannbot_dsl as dsl

    path = artifact_path(op, width)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _ready(path):
            loaded = dsl.load(str(path))
            # Another rank may have finished testing while we waited on flock.
            if verify_existing:
                verify(loaded)
            return loaded
        if path.exists():
            raise FileExistsError(f"Refusing to replace incomplete library {path}")
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            candidate = Path(staging) / path.name
            compiler = importlib.import_module("." + _module(op), __package__)
            compiler.compile_op(op, width).save(str(candidate))
            verify(dsl.load(str(candidate)))
            os.replace(_meta(candidate), _meta(path))
            os.link(candidate, path)  # Atomic, fails on EEXIST even if a writer ignores flock.
    return dsl.load(str(path))


_loaded = {}


def _load(op, width, lazy, *, cached_only=False):
    try:
        path = artifact_path(op, width)
        key = (op, width, str(path))
        if cached_only or key in _loaded:
            return _loaded.get(key)
        if _ready(path):
            import cannbot_dsl as dsl

            fn = dsl.load(str(path))
        elif lazy and op not in (HC_OP, KV_OP):
            # HC and KV need the offline gate with the native custom operators.
            from .accuracy import check_accuracy

            fn = build(op, width, lambda fn: check_accuracy(fn, op, width), verify_existing=False)
        else:
            return None
        if callable(fn):
            _loaded[key] = fn
            return fn
    except Exception:
        logger.warning("CBD %s H=%s unavailable, using stock implementation", op, width, exc_info=True)
    return None


def is_capturing():
    import torch

    probe = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    if callable(probe) and probe():
        return True
    if not is_forward_context_available():
        return False
    ctx = get_forward_context()
    # Ascend V2's _EXTRA_CTX proxy stores capturing in additional_kwargs.
    return bool(getattr(ctx, "capturing", False) or (getattr(ctx, "additional_kwargs", None) or {}).get("capturing"))


def preload_all(warmup=None):
    """Load enabled prebuilt libraries only. A failed warmup stays on stock until retry."""
    if is_capturing():
        return
    for op, widths in OPS.items():
        if op == HC_OP:
            enabled = envs.VLLM_ASCEND_CBD_HC_POST_NORM
        elif op == KV_OP:
            enabled = envs.VLLM_ASCEND_CBD_KV_NORM_ROPE
        elif op == "rmsnorm_mxquant":
            enabled = envs.VLLM_ASCEND_CBD_RMSNORM_MXQUANT
        else:
            enabled = envs.VLLM_ASCEND_CBD_CLIPPED_SWIGLU
        if not enabled:
            continue
        for width in widths:
            fn = _load(op, width, lazy=False)
            if fn is not None and warmup is not None:
                try:
                    warmup(op, width, fn)
                except Exception:
                    _loaded.pop((op, width, str(artifact_path(op, width))), None)
                    logger.warning("CBD %s H=%s warmup failed, using stock implementation", op, width, exc_info=True)


def lookup(op, width):
    # A late artifact must wait for the next preload, never dlopen during capture.
    if is_capturing():
        return _load(op, width, lazy=False, cached_only=True)
    return _load(op, width, envs.VLLM_ASCEND_CBD_ALLOW_LAZY_COMPILE)


def clear_cbd_cache():
    """Forget callable and source-path references without unlinking mapped libraries."""
    _loaded.clear()
    artifact_path.cache_clear()
