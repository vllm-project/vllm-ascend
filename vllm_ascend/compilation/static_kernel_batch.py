# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
import socket
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_node_count
from vllm.distributed.utils import create_tcp_store, init_gloo_process_group
from vllm.logger import logger

from vllm_ascend.ascend_config import AscendCompilationConfig
from vllm_ascend.compilation.static_kernel import static_kernel_compile_options

# npugraph_ex has no public collection-only interface. Keep the existing
# private helper calls here and fail closed if the runtime lacks the contract.
_REQUIRED_HELPERS = (
    "_fx_func_run",
    "_compute_opc_compile_jobs",
    "_is_in_blacklist",
    "get_op_hash",
    "safe_resolve_output_dir",
    "static_compile",
    "_get_cache_path",
    "_get_static_kernel_cache_key",
    "_get_super_kernel_config_str",
    "_query_static_kernel_cache",
    "_update_static_kernel_cache",
    "_install_run_packages",
)
_COMPILE_GROUP_HOST = "127.0.0.1"
_COMPILE_GROUP_JOIN_TIMEOUT = timedelta(minutes=3)
_COMPILE_GROUP_TIMEOUT = timedelta(minutes=30)


def _uses_legacy_compiler(backend: ModuleType) -> bool:
    return "json_count" not in signature(backend._compute_opc_compile_jobs).parameters


def _backend_compatibility_reason(reason: str, backend: ModuleType | None = None) -> str:
    versions = ", ".join(
        f"{name}={getattr(sys.modules.get(name), '__version__', None) or 'unknown'}"
        for name in ("npugraph_ex", "torch_npu")
    )
    source = getattr(backend, "__file__", None) or "unavailable"
    return (
        f"{reason}. Check the installed npugraph_ex/torch_npu versions and their matching "
        f"TorchAir static-kernel implementation; updating a TorchAir source checkout alone "
        f"may not update the loaded runtime. Runtime: {versions}; static_kernel source: {source}"
    )


def get_static_kernel_batch_backend(vllm_config: VllmConfig) -> tuple[ModuleType | None, str | None]:
    parallel = vllm_config.parallel_config
    world_size = parallel.world_size * parallel.data_parallel_size
    if world_size > 1 and not _supports_multi_card_batch(vllm_config):
        return None, "multi-card batching requires single-node TP/DP with PP=1 and non-elastic workers"
    if vllm_config.speculative_config is not None:
        return None, "speculative decoding is not supported"
    model = vllm_config.model_config
    if vllm_config.is_mm_encoder_only or model.supports_multimodal_inputs or model.is_encoder_decoder:
        return None, "encoder and multimodal capture are not supported"
    try:
        from npugraph_ex._acl_concrete_graph import static_kernel
    except ImportError as error:
        return None, _backend_compatibility_reason(f"npugraph_ex static kernel helpers are unavailable: {error}")
    if not getattr(static_kernel, "_use_process_isolation", False):
        return None, _backend_compatibility_reason("isolated static kernel installation is unavailable", static_kernel)
    missing = [name for name in _REQUIRED_HELPERS if not callable(getattr(static_kernel, name, None))]
    if world_size > 1 and not callable(getattr(static_kernel, "_merge_dump_json", None)):
        missing.append("_merge_dump_json")
    missing.extend(
        name
        for name in ("_installed_run_pkgs", "_current_install_path", "_compiled_op_set")
        if not hasattr(static_kernel, name)
    )
    if world_size > 1 and not hasattr(static_kernel, "_uninstall_paths"):
        missing.append("_uninstall_paths")
    if missing:
        return None, _backend_compatibility_reason(
            f"npugraph_ex static kernel helpers or state are missing: {', '.join(missing)}", static_kernel
        )
    try:
        legacy_compiler = _uses_legacy_compiler(static_kernel)
        if legacy_compiler:
            signature(static_kernel._compute_opc_compile_jobs).bind()
    except (TypeError, ValueError):
        return None, _backend_compatibility_reason(
            "npugraph_ex compiler jobs helper has an unsupported signature", static_kernel
        )
    if legacy_compiler:
        missing = [
            name
            for name in ("format_super_kernel_options", "_get_compiler_log_level")
            if not callable(getattr(static_kernel, name, None))
        ]
        if missing:
            return None, _backend_compatibility_reason(
                f"npugraph_ex compiler helpers are missing: {', '.join(missing)}", static_kernel
            )
    return static_kernel, None


def _supports_multi_card_batch(vllm_config: VllmConfig) -> bool:
    parallel = vllm_config.parallel_config
    return (
        parallel.world_size * parallel.data_parallel_size > 1
        and parallel.pipeline_parallel_size == 1
        and parallel.tensor_parallel_size == parallel.world_size
        and parallel.local_world_size == parallel.world_size
        and not getattr(parallel, "enable_elastic_ep", False)
        and get_node_count() == 1
    )


def create_static_kernel_batch_group(
    vllm_config: VllmConfig, config: AscendCompilationConfig
) -> torch.distributed.ProcessGroup | None:
    """Create an independent CPU group using only the inference worker identities."""
    port = config.static_kernel_compile_port
    if not config.enable_static_kernel_batch or port is None or not _supports_multi_card_batch(vllm_config):
        return None
    parallel = vllm_config.parallel_config
    world_size = parallel.world_size * parallel.data_parallel_size
    if torch.distributed.get_world_size() != world_size:
        raise RuntimeError("Static kernel batching requires the complete inference worker world")
    rank = torch.distributed.get_rank()
    with ExitStack() as stack:
        listener = None
        if rank == 0:
            listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((_COMPILE_GROUP_HOST, port))
            listener.listen()
        store = create_tcp_store(
            _COMPILE_GROUP_HOST,
            port,
            listen_socket=listener,
            world_size=world_size,
            is_master=rank == 0,
            timeout=_COMPILE_GROUP_JOIN_TIMEOUT,
            use_libuv=False,
        )
    return init_gloo_process_group(
        torch.distributed.PrefixStore("ascend_static_kernel", store), rank, world_size, _COMPILE_GROUP_TIMEOUT
    )


def check_static_kernel_batch_errors(
    group: torch.distributed.ProcessGroup | None, error: str | None, stage: str
) -> None:
    errors = [error]
    if group is not None:
        errors = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(errors, error, group=group)
    failures = [f"group rank {rank}: {message}" for rank, message in enumerate(errors) if message is not None]
    if failures:
        raise RuntimeError(f"Static kernel batch {stage} failed: {'; '.join(failures)}")


@dataclass(frozen=True)
class StaticKernelBatchResult:
    unique_jsons: int
    compiler_calls: int
    cache_hits: int


class StaticKernelCompileBatch:
    """Dump ordinary model forwards and install the batch before graph capture."""

    def __init__(
        self,
        backend: ModuleType,
        config: AscendCompilationConfig,
        directory: Path,
        completed_ops: set[str],
        group: torch.distributed.ProcessGroup | None = None,
    ):
        self.backend = backend
        self.group = group
        self.directory = directory
        self.selected_dir = directory / "ops"
        self.selected_dir.mkdir()
        self.options = static_kernel_compile_options(config)
        self._config_str = backend._get_super_kernel_config_str(self.options) or "none"
        # Only successful batches populate this capture-local set. The stock
        # _compiled_op_set reserves entries before compilation and is not proof
        # of a successful install, so do not use it to skip collection.
        self._completed_ops = completed_ops
        self._compile_keys: set[str] = set()
        self._result: StaticKernelBatchResult | None = None
        self.dump_bytes = 0

    @property
    def unique_jsons(self) -> int:
        return len(self._compile_keys)

    def collect(self, forward_fn: Callable[[CUDAGraphMode], None]) -> None:
        if self._result is not None:
            raise RuntimeError("Cannot collect operators after flushing the static kernel batch")

        def collect_forward() -> None:
            forward_fn(CUDAGraphMode.NONE)

        with TemporaryDirectory(prefix="dump_", dir=self.directory) as raw:
            dump_dir = Path(raw)
            # Keep the installed helper's eager/capture behavior unchanged.
            # Finish input preparation before entering any temporary capture
            # used by the backend to dump ACL operator descriptions.
            torch.npu.synchronize()
            self.backend._fx_func_run((), collect_forward, {}, dump_dir)
            # Match TorchAir's directory precedence without get_compile_dir(),
            # which reserves entries in its immediate-compilation registry.
            dirs = sorted(p for p in dump_dir.iterdir() if p.is_dir())
            selected = next((p for p in dirs if p.name.endswith("_opcompile")), None)
            if selected is None:
                selected = next((p for p in dirs if p.name.endswith("_debug")), None)
            if selected is None:
                return
            for source in sorted(selected.glob("*.json")):
                if not source.is_file() or self.backend._is_in_blacklist(source.name):
                    continue
                digest = self.backend.get_op_hash(source)
                compile_key = f"{digest}:{self._config_str}"
                if compile_key in self._compile_keys or compile_key in self._completed_ops:
                    continue
                target = self.selected_dir / source.name
                suffix = 1
                while target.exists():
                    target = self.selected_dir / f"{source.stem}_{suffix}{source.suffix}"
                    suffix += 1
                size = source.stat().st_size
                source.replace(target)
                self._compile_keys.add(compile_key)
                self.dump_bytes += size

    def flush(self) -> StaticKernelBatchResult:
        if self._result is not None:
            return self._result
        if self.group is not None:
            # Empty ranks must still participate: another rank may have JSONs.
            result = self._flush_multi_card()
        elif not self._compile_keys:
            self._result = StaticKernelBatchResult(0, 0, 0)
            return self._result
        else:
            cache_hit = self._compile_and_install()
            result = StaticKernelBatchResult(self.unique_jsons, int(not cache_hit), int(cache_hit))
        # Publish success only after every package is installed and selected.
        # Descriptor readiness belongs to the capture coordinator; there is
        # no FX compiled_shape state in this path.
        self._completed_ops.update(self._compile_keys)
        self.backend._compiled_op_set.update(self._compile_keys)
        self._result = result
        return self._result

    def _flush_multi_card(self) -> StaticKernelBatchResult:
        group = self.group
        assert group is not None
        rank = group.rank()
        # torch_npu's gather_object resolves the root via the default group's
        # rank registry. Exchange only file manifests on this standalone group.
        manifests: list[Any] = [None] * group.size()
        torch.distributed.all_gather_object(manifests, (self.selected_dir, self._compile_keys), group=group)
        outcome: tuple[Any, Any, Any] | None = None
        if rank == 0:
            try:
                expected_keys = set().union(*(keys for _, keys in manifests))
                if not expected_keys:
                    result = StaticKernelBatchResult(0, 0, 0)
                else:
                    with TemporaryDirectory(prefix="merged_", dir=self.directory) as directory:
                        merged = self.backend._merge_dump_json([path for path, _ in manifests], Path(directory))
                        if merged is None:
                            raise RuntimeError("Could not merge the workers' operator descriptions")
                        merged_keys = {
                            f"{self.backend.get_op_hash(path)}:{self._config_str}" for path in merged.glob("*.json")
                        }
                        if merged_keys != expected_keys:
                            raise RuntimeError("Merged operator descriptions do not match the workers' JSON manifests")
                        cache_hit = self._compile_and_install(merged, reselect=False)
                    result = StaticKernelBatchResult(len(expected_keys), int(not cache_hit), int(cache_hit))
                install_info = (
                    (self.backend._current_install_path, self.backend._uninstall_paths) if result.unique_jsons else None
                )
                outcome = (None, result, install_info)
            except Exception as failure:
                # Report root failures before any peer enters reselect.
                outcome = (f"{type(failure).__name__}: {failure}", None, None)
        outcomes: list[Any] = [None] * group.size()
        torch.distributed.all_gather_object(outcomes, outcome, group=group)
        error, result, install_info = outcomes[0]
        if error is not None:
            raise RuntimeError(f"Static kernel batch root compilation/install failed: {error}")
        if result.unique_jsons:
            # Borrow the owner's path without changing peer cleanup ownership.
            # The worker shutdown barrier precedes the owner's native cleanup.
            assert install_info is not None
            install_path, uninstall_paths = install_info
            self.backend.__dict__["_current_install_path"] = install_path
            for script in uninstall_paths:
                if script not in self.backend._uninstall_paths:
                    self.backend._uninstall_paths.append(script)
            error = None
            try:
                self._hold_install_lease()
                torch.npu._aclnn_reselect_static_kernel_with_path(str(self.backend._current_install_path))
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"
            check_static_kernel_batch_errors(group, error, "reselect")
        return result

    def _compile_and_install(self, selected_dir: Path | None = None, *, reselect: bool = True) -> bool:
        backend = self.backend
        selected_dir = self.selected_dir if selected_dir is None else selected_dir
        output = backend.safe_resolve_output_dir(None)
        cache_file = cache_key = cached_dir = None
        if not self.options["disable_static_kernel_compile_cache"]:
            cache_file = backend._get_cache_path(output)
            if cache_file is not None:
                cache_key = backend._get_static_kernel_cache_key(selected_dir, self.options)
                cached_dir = backend._query_static_kernel_cache(cache_file, cache_key)

        if cached_dir is not None:
            output.rmdir()
            package_dir = cached_dir
        else:
            if _uses_legacy_compiler(backend):
                self._compile_legacy(output, selected_dir)
            elif not backend.static_compile(output, selected_dir, config=self.options):
                raise RuntimeError(f"Static kernel batch compilation failed: output directory {output}")
            package_dir = output

        self._install_and_reselect(package_dir, reselect=reselect)
        if cached_dir is None and cache_file is not None:
            backend._update_static_kernel_cache(cache_file, cache_key, output)
        return cached_dir is not None

    def _compile_legacy(self, output: Path, selected_dir: Path) -> None:
        # Older backends cannot cap -j by the batch size. Keep their flags and
        # job budget, but invoke the compiler here without patching the backend.
        backend = self.backend
        json_count = sum(path.is_file() for path in selected_dir.glob("*.json"))
        jobs = max(1, min(int(backend._compute_opc_compile_jobs()), json_count))
        cmd = [
            "op_compiler",
            "-p",
            str(selected_dir),
            "-v",
            torch.npu.get_device_name(),
            "-j",
            str(jobs),
            "-o",
            str(output),
        ]
        if self.options["super_kernel_optimize"]:
            cmd.append("--enable_super_kernel")
            options = backend.format_super_kernel_options(
                self.options.get("super_kernel_optimize_options"), self.options.get("super_kernel_debug_options")
            )
            if options:
                cmd.extend(["--super_kernel_options", options])
        log_level = backend._get_compiler_log_level()
        if log_level is not None:
            cmd.extend(["-l", log_level])
        is_gte_cann_9 = torch.npu.utils._is_gte_cann_version("9.0.0", module="CANN")
        if is_gte_cann_9:
            cmd.extend(["-f", "true"])
        logger.debug("Static kernel batch compiler command: %s", cmd)
        try:
            result = subprocess.run(cmd, check=True, capture_output=not is_gte_cann_9, text=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"Static kernel batch compilation failed: output directory {output}; {error.stdout}\n{error.stderr}"
            ) from error
        logger.debug("Static kernel batch compiler output: %s\n%s", result.stdout, result.stderr)

    def _install_and_reselect(self, package_dir: Path, *, reselect: bool = True) -> None:
        backend = self.backend
        packages = [p for p in package_dir.glob("*.run") if p.is_file()]
        if not packages:
            raise RuntimeError(f"No static kernel run packages in {package_dir}")
        backend._install_run_packages(package_dir)

        # The stock installer warns on failure and records only successful
        # packages. Check every package before marking the batch ready.
        failed = [p.name for p in packages if backend.get_op_hash(p) not in backend._installed_run_pkgs]
        if len(failed) == len(packages):
            raise RuntimeError(f"Static kernel package installation failed in {package_dir}: {failed}")
        self._hold_install_lease()
        if failed:
            raise RuntimeError(f"Static kernel package installation failed in {package_dir}: {failed}")

        if reselect:
            # Use the stock primitive directly so its errors propagate.
            torch.npu._aclnn_reselect_static_kernel_with_path(str(backend._current_install_path))

    def _hold_install_lease(self) -> None:
        backend = self.backend
        install_path = backend._current_install_path
        if install_path is None:
            raise RuntimeError("No isolated install path for static kernel packages")
        install_path = Path(install_path)
        acquire = getattr(backend, "_acquire_uninstall_script_lock", None)
        locks = getattr(backend, "_uninstall_script_locks", None)
        if not callable(acquire) or locks is None:
            # Native backends without leases use installation ownership and
            # the existing worker shutdown barrier to protect live graphs.
            return
        uninstall = str(install_path / "static_kernel" / "ai_core" / "uninstall.sh")
        acquire(uninstall)
        lease = locks.get(uninstall)
        if lease is None or lease[0] != os.getpid():
            raise RuntimeError(f"Could not hold the static kernel install lease: {uninstall}")
