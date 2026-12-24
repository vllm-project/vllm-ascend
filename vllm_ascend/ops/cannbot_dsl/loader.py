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

from vllm_ascend import envs

logger = logging.getLogger(__name__)
_ROOT = Path("/mnt/share/t00886357/dsv4.1_tree")
OPS = {"clipped_swiglu_bf16": (2304,), "clipped_swiglu_mxquant": (2304,), "rmsnorm_mxquant": (5120, 1280, 1536, 512)}


def cache_dir():
    if path := envs.VLLM_ASCEND_CBD_CACHE_DIR:
        return Path(path).expanduser()
    if _ROOT.is_dir():
        return _ROOT / "redrsi_hotswap/cache/cbd_dso"
    return Path.home() / ".cache/vllm_ascend/cbd_dso"


def _module(op):
    return "rmsnorm_mxquant" if op == "rmsnorm_mxquant" else "clipped_swiglu_mxquant"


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


@cache
def _load(op, width, lazy):
    try:
        path = artifact_path(op, width)
        if _ready(path):
            import cannbot_dsl as dsl

            return dsl.load(str(path))
        if lazy:
            from .accuracy import check_accuracy

            return build(op, width, lambda fn: check_accuracy(fn, op, width), verify_existing=False)
    except Exception:
        logger.warning("CBD %s H=%s unavailable, using stock implementation", op, width, exc_info=True)
    return None


def lookup(op, width):
    import torch

    # Do not compile, allocate test inputs or synchronize while recording an ACL graph.
    lazy = envs.VLLM_ASCEND_CBD_ALLOW_LAZY_COMPILE and not torch.npu.is_current_stream_capturing()
    return _load(op, width, lazy)


def clear_cbd_cache():
    """Forget both hits and misses without unlinking any mapped libraries."""
    _load.cache_clear()
    artifact_path.cache_clear()
