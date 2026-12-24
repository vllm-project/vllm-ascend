# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_node_count
from vllm.distributed.utils import StatelessProcessGroup, init_gloo_process_group

from vllm_ascend.ascend_config import AscendCompilationConfig
from vllm_ascend.compilation.static_kernel import static_kernel_compile_options

# npugraph_ex has no public collection-only interface. Keep the existing
# private helper calls here and fail closed if the runtime lacks the contract.
_REQUIRED_HELPERS = (
    "_fx_func_run",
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
_COMPILE_GROUP_JOIN_TIMEOUT_S = 180
_COMPILE_GROUP_TIMEOUT = timedelta(minutes=30)


def _backend_compatibility_reason(reason: str, backend: ModuleType | None = None) -> str:
    versions = ", ".join(
        f"{name}={getattr(sys.modules.get(name), '__version__', None) or 'unknown'}"
        for name in ("npugraph_ex", "torch_npu")
    )
    source = getattr(backend, "__file__", None) or "unavailable"
    return f"{reason}. Check the installed runtime ({versions}, static_kernel source: {source})"


def get_static_kernel_batch_backend(vllm_config: VllmConfig) -> tuple[ModuleType | None, str | None]:
    world_size = vllm_config.parallel_config.world_size_across_dp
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
    helpers = _REQUIRED_HELPERS + (("_merge_dump_json",) if world_size > 1 else ())
    state: tuple[str, ...] = ("_installed_run_pkgs", "_current_install_path", "_compiled_op_set")
    if world_size > 1:
        state += ("_uninstall_paths",)
    missing = [name for name in helpers if not callable(getattr(static_kernel, name, None))]
    missing += [name for name in state if not hasattr(static_kernel, name)]
    if missing:
        return None, _backend_compatibility_reason(
            f"npugraph_ex static kernel helpers or state are missing: {', '.join(missing)}", static_kernel
        )
    return static_kernel, None


def _supports_multi_card_batch(vllm_config: VllmConfig) -> bool:
    parallel = vllm_config.parallel_config
    return (
        parallel.world_size_across_dp > 1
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
    world_size = vllm_config.parallel_config.world_size_across_dp
    if torch.distributed.get_world_size() != world_size:
        raise RuntimeError("Static kernel batching requires the complete inference worker world")
    rank = torch.distributed.get_rank()
    store = StatelessProcessGroup.create(
        _COMPILE_GROUP_HOST, port, rank, world_size, store_timeout=_COMPILE_GROUP_JOIN_TIMEOUT_S
    ).store
    return init_gloo_process_group(
        torch.distributed.PrefixStore("ascend_static_kernel", store), rank, world_size, _COMPILE_GROUP_TIMEOUT
    )


def gather_static_kernel_objects(group: torch.distributed.ProcessGroup | None, value: Any) -> list[Any]:
    if group is None:
        return [value]
    values: list[Any] = [None] * group.size()
    torch.distributed.all_gather_object(values, value, group=group)
    return values


@contextmanager
def static_kernel_batch_step(group: torch.distributed.ProcessGroup | None, stage: str) -> Iterator[None]:
    """Let every worker observe a local failure before continuing."""
    error = None
    try:
        yield
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
    errors = gather_static_kernel_objects(group, error)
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
        group: torch.distributed.ProcessGroup | None = None,
    ):
        self.backend = backend
        self.group = group
        self.directory = directory
        self.selected_dir = directory / "ops"
        self.selected_dir.mkdir()
        self.options = static_kernel_compile_options(config)
        self._config_str = backend._get_super_kernel_config_str(self.options) or "none"
        # The backend reserves keys before compilation. Deduplicate this batch
        # independently and publish keys only after a successful install.
        self._compile_keys: set[str] = set()
        self._result: StaticKernelBatchResult | None = None
        self.dump_bytes = 0

    def collect(self, forward_fn: Callable[[CUDAGraphMode], None]) -> None:
        if self._result is not None:
            raise RuntimeError("Cannot collect operators after flushing the static kernel batch")

        with TemporaryDirectory(prefix="dump_", dir=self.directory) as raw:
            dump_dir = Path(raw)
            # Keep the installed helper's eager/capture behavior unchanged.
            # Finish input preparation before entering any temporary capture
            # used by the backend to dump ACL operator descriptions.
            torch.npu.synchronize()
            self.backend._fx_func_run((), lambda: forward_fn(CUDAGraphMode.NONE), {}, dump_dir)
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
                if compile_key in self._compile_keys:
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
        elif self._compile_keys:
            result = self._compile_and_install(self.selected_dir, len(self._compile_keys))
        else:
            result = StaticKernelBatchResult(0, 0, 0)
        # Publish success only after every package is installed and selected.
        self.backend._compiled_op_set.update(self._compile_keys)
        self._result = result
        return self._result

    def _flush_multi_card(self) -> StaticKernelBatchResult:
        group = self.group
        assert group is not None
        # torch_npu's gather_object resolves the root via the default group's
        # rank registry. Exchange only file manifests on this standalone group.
        manifests = gather_static_kernel_objects(group, (self.selected_dir, self._compile_keys))
        if not any(keys for _, keys in manifests):
            return StaticKernelBatchResult(0, 0, 0)

        outcome: tuple[StaticKernelBatchResult, Path, list[str]] | str | None = None
        if group.rank() == 0:
            try:
                expected_keys = set().union(*(keys for _, keys in manifests))
                with TemporaryDirectory(prefix="merged_", dir=self.directory) as directory:
                    merged = self.backend._merge_dump_json([path for path, _ in manifests], Path(directory))
                    if merged is None:
                        raise RuntimeError("Could not merge the workers' operator descriptions")
                    merged_keys = {
                        f"{self.backend.get_op_hash(path)}:{self._config_str}" for path in merged.glob("*.json")
                    }
                    if merged_keys != expected_keys:
                        raise RuntimeError("Merged operator descriptions do not match the workers' JSON manifests")
                    result = self._compile_and_install(merged, len(expected_keys))
                outcome = (result, self.backend._current_install_path, self.backend._uninstall_paths)
            except Exception as failure:
                # Report root failures before any peer enters reselect.
                outcome = f"{type(failure).__name__}: {failure}"
        root = gather_static_kernel_objects(group, outcome)[0]
        if isinstance(root, str):
            raise RuntimeError(f"Static kernel batch root compilation/install failed: {root}")
        result, install_path, uninstall_paths = root
        with static_kernel_batch_step(group, "reselect"):
            if group.rank() != 0:
                # Borrow the installation without transferring cleanup ownership.
                self.backend.__dict__["_current_install_path"] = install_path
                for script in uninstall_paths:
                    if script not in self.backend._uninstall_paths:
                        self.backend._uninstall_paths.append(script)
                self._hold_install_lease()
            torch.npu._aclnn_reselect_static_kernel_with_path(str(install_path))
        return result

    def _compile_and_install(self, selected_dir: Path, count: int) -> StaticKernelBatchResult:
        backend = self.backend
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
            # Use the installed compiler's job policy and CANN-specific flags.
            if not backend.static_compile(output, selected_dir, config=self.options):
                raise RuntimeError(f"Static kernel batch compilation failed: output directory {output}")
            package_dir = output

        self._install_packages(package_dir)
        if self.group is None:
            torch.npu._aclnn_reselect_static_kernel_with_path(str(backend._current_install_path))
        if cached_dir is None and cache_file is not None:
            backend._update_static_kernel_cache(cache_file, cache_key, output)
        return StaticKernelBatchResult(count, int(cached_dir is None), int(cached_dir is not None))

    def _install_packages(self, package_dir: Path) -> None:
        backend = self.backend
        packages = [p for p in package_dir.glob("*.run") if p.is_file()]
        if not packages:
            raise RuntimeError(f"No static kernel run packages in {package_dir}")
        backend._install_run_packages(package_dir)

        # The stock installer warns on failure and records only successful
        # packages. Check every package before marking the batch ready.
        failed = [p.name for p in packages if backend.get_op_hash(p) not in backend._installed_run_pkgs]
        # Protect any successfully installed packages until the worker shuts down.
        if len(failed) < len(packages):
            self._hold_install_lease()
        if failed:
            raise RuntimeError(f"Static kernel package installation failed in {package_dir}: {failed}")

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
