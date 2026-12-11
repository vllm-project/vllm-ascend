# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fine-grained locking and fast manifest index for CATLASS TLA kernels.

CATLASS stores each compiled kernel under ``<cache_dir>/<cache_key>/`` with a
self-contained ``manifest.json``, ``lowered.mlir`` and ``kernel.o``. Calling
``tla.compile`` on a warm disk cache still executes Python AST/MLIR frontend
lowering (``BaseDSL()._lower``, ~1-2s per kernel) simply to recompute
``cache_key``. Wrapping ``tla.compile`` in a single global file lock further
serializes all 8 local workers on a node even when they compile distinct
shapes or read already-compiled artifacts.

This module provides:
1. A deterministic specialization signature hash built from the kernel source
   tree hash, compiler/toolchain identity, ``_Tensor.__cache_key__`` metadata,
   runtime scalar types, and ``Constexpr`` values.
2. A lock-free fast path that maps ``sig_hash -> cache_key`` and reconstructs
   ``JitCompiledFunction`` directly from ``manifest.json`` in ~1.5 ms without
   invoking ``BaseDSL()._lower()``.
3. A per-signature ``FileLock`` (``locks/<sig_hash>.lock``) so local workers
   assigned disjoint shapes compile in parallel across all CPU cores while
   duplicate requests for the same uncached shape compile once and load via
   the fast index.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import catlass.execution as catlass_exec
import catlass.tla as tla
from catlass.base_dsl.core import BaseDSL
from filelock import FileLock
from vllm.logger import init_logger

logger = init_logger(__name__)

_FAST_INDEX_DIRNAME = "vllm-ascend-fast-index-v1"
_LOCKS_DIRNAME = "vllm-ascend-locks-v1"
_SOURCE_TREE_HASH_CACHE: dict[Path, str] = {}
_TOOLCHAIN_META_CACHE: tuple[str, str, str] | None = None


def _toolchain_metadata() -> tuple[str, str, str]:
    global _TOOLCHAIN_META_CACHE
    if _TOOLCHAIN_META_CACHE is None:
        try:
            pkg_ver = version("ascend-catlass")
        except PackageNotFoundError:
            try:
                pkg_ver = f"dsl-{version('ascend-catlass-dsl')}"
            except PackageNotFoundError:
                pkg_ver = "unknown"
        resolve_bridge = getattr(catlass_exec, "resolve_bridge_extension_path", None)
        find_hivmc = getattr(catlass_exec, "_find_hivmc_a5", None)
        bridge = resolve_bridge() if callable(resolve_bridge) else None
        hivmc = find_hivmc() if callable(find_hivmc) else None
        _TOOLCHAIN_META_CACHE = (
            pkg_ver,
            "" if bridge is None else str(bridge),
            "" if hivmc is None else str(hivmc),
        )
    return _TOOLCHAIN_META_CACHE


def _kernel_source_tree_hash(fn: Any) -> str:
    """Hash the Python source directory owning ``fn`` once per process."""
    src_file = inspect.getsourcefile(fn)
    if src_file is None:
        return getattr(fn, "__qualname__", repr(fn))
    src_path = Path(src_file).resolve()
    # QLI splits helper @tla.jit bodies across sibling files in ops/catlass/qli/;
    # QSFA lives in ops/catlass/mixed_quant_sparse_flash_mla_quant_mode2.py.
    key_path = src_path.parent if src_path.parent.name == "qli" else src_path
    cached = _SOURCE_TREE_HASH_CACHE.get(key_path)
    if cached is not None:
        return cached

    digest = hashlib.sha256()
    files = sorted(key_path.glob("*.py")) if key_path.is_dir() else [key_path]
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    result = digest.hexdigest()
    _SOURCE_TREE_HASH_CACHE[key_path] = result
    return result


def _normalize_arg_for_signature(arg: Any) -> Any:
    """Convert one compile argument into a JSON-serializable specialization descriptor."""
    cache_key = getattr(arg, "__cache_key__", None)
    if cache_key is not None:
        return ["tensor", type(arg).__qualname__, _normalize_plain(cache_key)]
    # Typed runtime scalars (tla.Int32, tla.Float32, ...): lowering specializes
    # on their static scalar type rather than their live host scalar value.
    if hasattr(arg, "dtype") and hasattr(arg, "width") and not isinstance(arg, (int, float, str, bytes)):
        return [
            "scalar",
            type(arg).__module__,
            type(arg).__qualname__,
            str(arg.dtype),
            int(arg.width),
            bool(getattr(arg, "signed", False)),
        ]
    return _normalize_plain(arg)


def _normalize_plain(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", int(value)]
    if isinstance(value, float):
        return ["float", repr(float(value))]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, (tuple, list)):
        return ["seq", [_normalize_plain(item) for item in value]]
    if isinstance(value, frozenset):
        return ["fset", sorted(_normalize_plain(item) for item in value)]
    return ["repr", f"{type(value).__module__}.{type(value).__qualname__}:{value!r}"]


def compute_catlass_signature_hash(
    kernel: Any,
    args: tuple[Any, ...],
    *,
    options: Any,
    compile_options: Any,
) -> str:
    """Compute a deterministic SHA-256 signature for ``(kernel, args, options)``."""
    fn = getattr(kernel, "fn", kernel)
    payload = {
        "schema": _FAST_INDEX_DIRNAME,
        "toolchain": _toolchain_metadata(),
        "kernel_module": getattr(fn, "__module__", ""),
        "kernel_qualname": getattr(fn, "__qualname__", getattr(fn, "__name__", "")),
        "source_hash": _kernel_source_tree_hash(fn),
        "options": _normalize_plain(options),
        "arch_scope": str(getattr(compile_options, "arch_scope", "")),
        "kernel_mode": str(getattr(compile_options, "kernel_mode", "")),
        "args": [_normalize_arg_for_signature(arg) for arg in args],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _try_load_fast_indexed_artifact(
    kernel: Any,
    *,
    cache_dir: Path,
    index_path: Path,
    compile_options: Any,
) -> Any | None:
    """Reconstruct ``JitCompiledFunction`` from ``manifest.json`` without ``_lower()``."""
    if not getattr(compile_options, "cache_enabled", True) or getattr(compile_options, "force_recompile", False):
        return None
    if not index_path.exists():
        return None
    try:
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        cache_key = str(index_data["cache_key"])
        if not cache_key:
            return None
        artifact_dir = cache_dir / cache_key
        manifest_path = artifact_dir / "manifest.json"
        if not manifest_path.exists():
            return None
        cached = catlass_exec._load_manifest(manifest_path)
        entrypoint = str(cached["entrypoint"])
        static_metadata = catlass_exec._runtime_metadata_from_manifest(cached, entrypoint=entrypoint)
        if static_metadata is None or not catlass_exec._cache_manifest_has_current_workspace_abis(cached):
            return None
        kernel_binary_path = artifact_dir / str(cached["kernel_binary"])
        mlir_path = artifact_dir / str(cached["lowered_mlir"])
        if not kernel_binary_path.exists() or not mlir_path.exists():
            return None
        cached_pass_dump = cached.get("pass_ir_dump")
        pass_dump_path = artifact_dir / str(cached_pass_dump) if cached_pass_dump else None
        cached_kernel_abi, cached_abi_packer = catlass_exec._prepared_kernel_abi_from_manifest(
            cached, expected_entrypoint=static_metadata.entrypoint
        )
        fn = getattr(kernel, "fn", kernel)
        _, bridge_str, hivmc_str = _toolchain_metadata()
        compiled = catlass_exec._new_jit_compiled_function(
            cache_key=cache_key,
            cache_dir=artifact_dir,
            tlair_mlir="",
            lowered_llvm=mlir_path.read_text(encoding="utf-8"),
            entrypoint=entrypoint,
            compiler_bridge_path=Path(bridge_str) if bridge_str else None,
            hivmc_path=Path(hivmc_str) if hivmc_str else None,
            kernel_binary_path=kernel_binary_path,
            compile_option=catlass_exec._resolve_compile_option_from_metadata(compile_options, static_metadata),
            pass_ir_dump=(
                pass_dump_path.read_text(encoding="utf-8")
                if pass_dump_path is not None and pass_dump_path.exists()
                else ""
            ),
            kernel_abi=cached_kernel_abi,
            abi_packer=cached_abi_packer,
            runtime_metadata=static_metadata,
            ub_static_bytes=int(cached.get("ub_static_bytes", 0)),
            ub_programmable_bytes=int(cached.get("ub_programmable_bytes", 0)),
            ub_dynamic_base=int(cached.get("ub_dynamic_base", -1)),
            argument_trees=None,
            original_signature=BaseDSL()._get_signature(fn),
        )
        return compiled
    except Exception as exc:
        logger.debug("CATLASS fast-index load missed (%s); falling back to tla.compile.", exc)
        return None


def _write_fast_index_entry(index_path: Path, artifact: Any) -> None:
    artifacts = getattr(artifact, "artifacts", None)
    cache_key = getattr(artifacts, "cache_key", None)
    if not cache_key:
        return
    try:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = index_path.with_suffix(f".tmp.{os.getpid()}")
        tmp_path.write_text(
            json.dumps({"cache_key": str(cache_key)}) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, index_path)
    except OSError as exc:
        logger.debug("Failed to persist CATLASS fast-index entry %s: %s", index_path, exc)


def compile_catlass_kernel(
    kernel: Any,
    *args: Any,
    options: Any,
    log_prefix: str = "CATLASS_QLI",
) -> Any:
    """Compile or fast-load a CATLASS kernel with per-signature fine-grained locking."""
    name = getattr(kernel, "__name__", type(kernel).__name__)
    started = time.perf_counter()
    compile_options = catlass_exec.compile_option_for_launch(
        catlass_exec.compile_option_from_kwargs({"options": options})
    )
    cache_dir = compile_options.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    sig_hash = compute_catlass_signature_hash(
        kernel,
        args,
        options=options,
        compile_options=compile_options,
    )
    index_path = cache_dir / _FAST_INDEX_DIRNAME / f"{sig_hash}.json"

    # 1. Lock-free fast path: skip FileLock and BaseDSL()._lower() completely.
    fast_artifact = _try_load_fast_indexed_artifact(
        kernel,
        cache_dir=cache_dir,
        index_path=index_path,
        compile_options=compile_options,
    )
    if fast_artifact is not None:
        logger.debug(
            "%s_FAST_HIT pid=%d kernel=%s sig=%s elapsed_s=%.6f",
            log_prefix,
            os.getpid(),
            name,
            sig_hash[:12],
            time.perf_counter() - started,
        )
        return fast_artifact

    # 2. Per-signature lock: disjoint shapes across 8 workers compile in parallel;
    # concurrent requests for the exact same shape wait here and then hit fast-index.
    locks_dir = cache_dir / _LOCKS_DIRNAME
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / f"{sig_hash}.lock"

    with FileLock(str(lock_path)):
        fast_artifact = _try_load_fast_indexed_artifact(
            kernel,
            cache_dir=cache_dir,
            index_path=index_path,
            compile_options=compile_options,
        )
        if fast_artifact is not None:
            logger.debug(
                "%s_FAST_WAIT_HIT pid=%d kernel=%s sig=%s elapsed_s=%.6f",
                log_prefix,
                os.getpid(),
                name,
                sig_hash[:12],
                time.perf_counter() - started,
            )
            return fast_artifact

        logger.info("%s_COMPILE_START pid=%d kernel=%s", log_prefix, os.getpid(), name)
        artifact = tla.compile(kernel, *args, options=options)
        _write_fast_index_entry(index_path, artifact)

    logger.info(
        "%s_COMPILE_END pid=%d kernel=%s elapsed_s=%.6f",
        log_prefix,
        os.getpid(),
        name,
        time.perf_counter() - started,
    )
    return artifact
