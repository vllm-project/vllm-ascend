#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import copy
import functools
import hashlib
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from tempfile import NamedTemporaryFile
from threading import Lock
from types import ModuleType
from typing import Any, cast

import torch
import torch.fx as fx
import torch_npu
from torch._dynamo.backends.common import aot_autograd
from torch._inductor.compile_fx import graph_returns_tuple, make_graph_return_tuple
from torch._inductor.decomposition import select_decomp_table
from torch.fx import GraphModule
from vllm.compilation.compiler_interface import CompilerInterface
from vllm.config import VllmConfig
from vllm.config.utils import Range
from vllm.logger import logger
from vllm.utils.math_utils import round_up

from vllm_ascend.ascend_config import AscendCompilationConfig, get_ascend_config
from vllm_ascend.compilation.static_kernel import initialize_static_kernel_runtime
from vllm_ascend.utils import COMPILATION_PASS_KEY

# Temporarily replacing the backend's AOT entry point is process-wide. Allow
# one replacement at a time, and collect results only in its compilation context.
_NPUGRAPH_EX_PATCH_LOCK = Lock()
_NPUGRAPH_EX_COMPILE_CONTEXT: ContextVar[object | None] = ContextVar("npugraph_ex_compile", default=None)


def _artifact_signature(example_inputs: list[Any]) -> str:
    """Fingerprint the stable input contract used to identify a cached artifact."""
    input_types = []
    for value in example_inputs:
        dtype = getattr(value, "dtype", None)
        input_types.append(str(dtype) if dtype is not None else type(value).__qualname__)
    contract = f"{len(example_inputs)}:{','.join(input_types)}"
    return hashlib.sha256(contract.encode("utf-8")).hexdigest()[:16]


@contextmanager
def _capture_npugraph_ex_artifact(nfx: ModuleType | None, cache_enabled: bool) -> Iterator[list[Any]]:
    """Collect stage compiler results from one top-level AOT call."""
    captured: list[Any] = []
    owner = object()
    token = _NPUGRAPH_EX_COMPILE_CONTEXT.set(owner)
    lock_acquired = False
    try:
        # Newer torch_npu packages npugraph_ex without this private module. Keep
        # compiling normally, but skip artifact capture because the entry point
        # to attribute the result is unavailable.
        if nfx is None:
            yield captured
            return
        # A compile in progress should never block another compile or share its
        # cache capture. Older backends without this entry point still compile.
        lock_acquired = cache_enabled and _NPUGRAPH_EX_PATCH_LOCK.acquire(blocking=False)
        if not lock_acquired:
            yield captured
            return
        original_aot = nfx.__dict__.get("aot_module_simplified")
        if not callable(original_aot):
            yield captured
            return

        aot_calls = 0
        inside_aot = False

        def capture(compiler: Callable) -> Callable:
            @functools.wraps(compiler)
            def wrapped(*args, **kwargs):
                compiled = compiler(*args, **kwargs)
                if inside_aot and _NPUGRAPH_EX_COMPILE_CONTEXT.get() is owner:
                    captured.append(compiled)
                return compiled

            return wrapped

        @functools.wraps(original_aot)
        def collect_artifact(*args, **kwargs):
            nonlocal aot_calls, inside_aot
            if _NPUGRAPH_EX_COMPILE_CONTEXT.get() is not owner or inside_aot:
                return original_aot(*args, **kwargs)

            aot_calls += 1
            # The outer AOT stage returns the compiled subgraph. Auxiliary
            # compilation inside that stage cannot choose the cache artifact.
            for stage in ("fw_compiler", "inference_compiler"):
                compiler = kwargs.get(stage)
                if callable(compiler):
                    kwargs[stage] = capture(compiler)
            inside_aot = True
            try:
                return original_aot(*args, **kwargs)
            finally:
                inside_aot = False

        try:
            nfx.__dict__["aot_module_simplified"] = collect_artifact
            yield captured
        finally:
            nfx.__dict__["aot_module_simplified"] = original_aot
            if aot_calls != 1:
                captured.clear()
    finally:
        _NPUGRAPH_EX_COMPILE_CONTEXT.reset(token)
        if lock_acquired:
            _NPUGRAPH_EX_PATCH_LOCK.release()


def _save_npugraph_ex_artifact(cache_path: str, compiled_graph: Any) -> bool:
    get_code = getattr(compiled_graph, "get_code", None)
    py_code = get_code() if callable(get_code) else None
    if not isinstance(py_code, str) or not py_code:
        return False
    # Raw generated code cannot replay process-local Triton kernel indices.
    if "triton_kernel_wrapper" in py_code:
        logger.info("Skipping npugraph_ex cache for graph containing Triton kernels: %s", cache_path)
        return False

    cache_dir = os.path.dirname(cache_path)
    os.makedirs(cache_dir, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, delete=False) as cache_file:
            temp_path = cache_file.name
            cache_file.write(py_code)
        os.replace(temp_path, cache_path)
        temp_path = None
    finally:
        if temp_path is not None:
            with suppress(OSError):
                os.unlink(temp_path)
    logger.info("Saved compiled graph to cache: %s", cache_path)
    return True


@contextmanager
def _without_aot_autograd_cache() -> Iterator[None]:
    # Ascend graphs cannot be stored as Inductor OutputCode in the AOTAutograd cache.
    with torch._functorch.config.patch(
        enable_autograd_cache=False,
        enable_remote_autograd_cache=False,
    ):
        yield


def compile_fx(graph: GraphModule, example_inputs: list, inner_compile: Callable, decompositions: dict) -> Callable:
    recursive_compile_fx = functools.partial(compile_fx, inner_compile=inner_compile, decompositions=decompositions)

    if not graph_returns_tuple(graph):
        return make_graph_return_tuple(graph, example_inputs, recursive_compile_fx)
    with _without_aot_autograd_cache():
        return aot_autograd(fw_compiler=inner_compile)(graph, example_inputs)


def fusion_pass_compile(
    graph: fx.GraphModule,
    example_inputs: list[Any],
    compiler_config: dict[str, Any],
    compile_range: Range,
    key: str | None = None,
) -> tuple[Callable | None, Any | None]:
    def compile_inner(graph, example_inputs):
        current_pass_manager = compiler_config[COMPILATION_PASS_KEY]
        graph = current_pass_manager(graph)
        return graph

    decompositions = select_decomp_table()

    compiled_fn = compile_fx(
        graph=graph,
        example_inputs=example_inputs,
        inner_compile=compile_inner,
        decompositions=decompositions,
    )

    return compiled_fn, None


def _compute_decode_cudagraph_batch_sizes(vllm_config: VllmConfig) -> list[int]:
    num_spec_tokens = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
    uniform_decode_query_len = num_spec_tokens + 1
    max_num_tokens = vllm_config.scheduler_config.max_num_seqs * uniform_decode_query_len
    compilation_config = vllm_config.compilation_config
    capture_sizes = set(compilation_config.cudagraph_capture_sizes)
    if compilation_config.cudagraph_mode.separate_routine():
        # V2 uniform decode capture rounds token counts up to the query length.
        # With MTP5, for example, configured size 56 captures 60 tokens. Keep
        # the raw sizes as well for routines that do not perform this rounding.
        max_capture_size = compilation_config.max_cudagraph_capture_size
        capture_sizes.update(
            rounded
            for size in compilation_config.cudagraph_capture_sizes
            if (rounded := round_up(size, uniform_decode_query_len)) <= max_capture_size
        )
    return sorted(x for x in capture_sizes if max_num_tokens >= x >= uniform_decode_query_len)


def _configure_backend(
    config: Any,
    ascend_compilation_config: AscendCompilationConfig,
    vllm_config: VllmConfig,
    process_kwargs_options: Callable | None = None,
) -> None:
    if process_kwargs_options is not None:
        # npugraph_ex (both old and new): build options dict and use _process_kwargs_options.
        # It maps flat option names to nested config paths for old versions,
        # and directly setattr for new versions with flat CompilerConfig.
        # force_eager=True: execute FX graph in eager mode before graph capture.
        # inplace_pass=False: disable reinplace pass to avoid gelu fallback to CPU.
        options: dict[str, Any] = {
            "force_eager": True,
            "inplace_pass": False,
            "clone_input": False,
            "clone_output": False,
        }
        if ascend_compilation_config.enable_static_kernel:
            options["static_kernel_compile"] = True
            # Set sym_range to limit static kernel compilation to specified batch sizes.
            # PIECEWISE graphs capture and replay exactly at the cudagraph capture
            # sizes, so compile those shapes; other routes use decode batch sizes.
            compilation_config = vllm_config.compilation_config
            if compilation_config.cudagraph_mode.requires_piecewise_compilation():
                # Pieces are captured and replayed exactly at the cudagraph
                # capture sizes. Newer vllm resolves the prefill token grid
                # and the decode request grid separately, so prefer them and
                # cover both; fall back to the legacy unified sizes.
                prefill_sizes = getattr(compilation_config, "prefill_cudagraph_capture_token_sizes", None)
                decode_sizes = getattr(compilation_config, "decode_cudagraph_capture_request_sizes", None)
                if prefill_sizes is None and decode_sizes is None:
                    sym_range = list(compilation_config.cudagraph_capture_sizes or [])
                else:
                    sym_range = list(prefill_sizes or [])
                    sym_range.extend(size for size in decode_sizes or [] if size not in sym_range)
                options["_vllm_aclnn_static_kernel_sym_range"] = sym_range
            else:
                options["_vllm_aclnn_static_kernel_sym_range"] = _compute_decode_cudagraph_batch_sizes(vllm_config)
            if ascend_compilation_config.enable_super_kernel:
                options["super_kernel_optimize"] = True
        process_kwargs_options(config, {"options": options})
    else:
        # torchair (reduce-overhead): use nested config structure directly.
        # mode="reduce-overhead": use aclgraph mode, avoid fx graph to Ascend IR transformation.
        config.mode = "reduce-overhead"
        config.debug.run_eagerly = True
        # Disable reinplace pass to avoid gelu fallback to CPU causing host-device copy error.
        config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass = True
        if ascend_compilation_config.enable_static_kernel:
            config.experimental_config.aclgraph._aclnn_static_shape_kernel = True
            config.experimental_config.aclgraph._aclnn_static_shape_kernel_sym_value_range = (
                _compute_decode_cudagraph_batch_sizes(vllm_config)
            )


@_without_aot_autograd_cache()
def npugraph_ex_compile(
    graph: fx.GraphModule,
    example_inputs: list[Any],
    compiler_config: dict[str, Any],
    vllm_config: VllmConfig,
    ascend_compilation_config: AscendCompilationConfig,
    compile_range: Range,
    key: str | None = None,
    cache_dir: str | None = None,
) -> tuple[Callable | None, Any | None]:
    # Try npugraph_ex first, fall back to torchair for backward compatibility.
    try:
        import npugraph_ex as nge

        cache_path = (
            os.path.join(cache_dir, f"{key}_aot_v1_{_artifact_signature(example_inputs)}")
            if (cache_dir and key)
            else None
        )
        torch.npu.set_compile_mode(jit_compile=False)
        config = nge.CompilerConfig()
        # _process_kwargs_options exists in both old and new npugraph_ex,
        # but in different modules: new -> compiler_config, old -> npugraphex_config.
        try:
            from npugraph_ex.configs.compiler_config import _process_kwargs_options
        except ImportError:
            from npugraph_ex.configs.npugraphex_config import _process_kwargs_options
        _configure_backend(
            config, ascend_compilation_config, vllm_config, process_kwargs_options=_process_kwargs_options
        )
        try:
            import npugraph_ex.npu_fx_compiler as nfx
        except ImportError:
            # Newer torch_npu ships npugraph_ex as a separate package without
            # this private module. Keep compiling with npugraph_ex, just skip
            # artifact capture instead of falling back to torchair.
            nfx = None

        with _capture_npugraph_ex_artifact(nfx, cache_enabled=cache_path is not None) as captured:
            backend = nge.get_npu_backend(compiler_config=config)
            # torch.compile requires the output of the fx graph to be a tuple.
            if not graph_returns_tuple(graph):
                compiled_fn = make_graph_return_tuple(graph, example_inputs, backend)
            else:
                compiled_fn = backend(graph, example_inputs)

        if cache_path and (len(captured) != 1 or not _save_npugraph_ex_artifact(cache_path, captured[0])):
            cache_path = None
        return compiled_fn, (key, cache_path)
    except ImportError:
        import torchair

        torch.npu.set_compile_mode(jit_compile=False)
        config = torchair.CompilerConfig()
        _configure_backend(config, ascend_compilation_config, vllm_config)
        backend = torchair.get_npu_backend(compiler_config=config)
        # torch.compile requires the output of the fx graph to be a tuple
        if not graph_returns_tuple(graph):
            compiled_fn = make_graph_return_tuple(graph, example_inputs, backend)
        else:
            compiled_fn = backend(graph, example_inputs)
        return compiled_fn, None


class AscendCompiler(CompilerInterface):
    """
    AscendCompiler is a custom compiler interface for the Ascend platform.
    This class provides a method to compile a PyTorch FX graph module with
    specific configurations for graph fusion and decomposition.
    """

    name = "AscendCompiler"

    def compile_factors(self, vllm_config: VllmConfig) -> dict[str, Any]:
        self.vllm_config = vllm_config
        ascend_compilation_config = get_ascend_config().ascend_compilation_config

        factors = {
            "torch_npu_version": torch_npu.__version__,
            "enable_npugraph_ex": ascend_compilation_config.enable_npugraph_ex,
            "enable_static_kernel": ascend_compilation_config.enable_static_kernel,
            "enable_super_kernel": ascend_compilation_config.enable_super_kernel,
        }
        logger.info("AscendCompiler hash factors: %s", factors)
        return factors

    def initialize_cache(self, cache_dir: str, disable_cache: bool = False, prefix: str = "") -> None:
        """Initialize cache settings and runtime state before compiling or loading a graph."""
        self.cache_dir = cache_dir
        self.disable_cache = disable_cache
        ascend_compilation_config = get_ascend_config().ascend_compilation_config
        if ascend_compilation_config.enable_npugraph_ex and ascend_compilation_config.enable_static_kernel:
            initialize_static_kernel_runtime(self.vllm_config)

    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        compiler_config: dict[str, Any],
        compile_range: Range,
        key: str | None = None,
    ) -> tuple[Callable | None, Any | None]:
        # inductor can inplace modify the graph, so we need to copy it
        # see https://github.com/pytorch/pytorch/issues/138980
        graph = copy.deepcopy(graph)

        from torch._guards import detect_fake_mode

        current_fake_mode = detect_fake_mode()
        if current_fake_mode is not None:
            example_inputs = [
                current_fake_mode.from_tensor(inp)
                if (
                    isinstance(inp, torch.Tensor)
                    and hasattr(inp, "fake_mode")
                    and inp.fake_mode is not current_fake_mode
                )
                else inp
                for inp in example_inputs
            ]

        ascend_compilation_config = get_ascend_config().ascend_compilation_config
        if ascend_compilation_config.enable_npugraph_ex:
            cache_dir = None if getattr(self, "disable_cache", False) else getattr(self, "cache_dir", None)
            logger.info_once(
                "enable_npugraph_ex is enabled, which will bring graph compilation optimization.",
                scope="global",
            )
            assert hasattr(self, "vllm_config")
            return npugraph_ex_compile(
                graph,
                example_inputs,
                compiler_config,
                self.vllm_config,
                ascend_compilation_config,
                compile_range,
                key,
                cache_dir,
            )
        else:
            return fusion_pass_compile(graph, example_inputs, compiler_config, compile_range, key)

    def load(self, handle, graph, example_inputs, graph_index, compile_range):
        key, path = handle

        def recompile(reason: str):
            logger.info("npugraph_ex cache miss for key %s (%s), recompiling", key, reason)
            # Mirror the same pre-processing done in compile(): deepcopy the graph
            # to prevent make_graph_return_tuple from mutating the caller's copy,
            # and re-wrap FakeTensor inputs under the current fake mode to avoid
            # "fake mode mismatch" in aot_module_simplified.
            local_graph = copy.deepcopy(graph)
            local_inputs = example_inputs
            from torch._guards import detect_fake_mode

            current_fake_mode = detect_fake_mode()
            if current_fake_mode is not None:
                local_inputs = [
                    current_fake_mode.from_tensor(inp)
                    if (
                        isinstance(inp, torch.Tensor)
                        and hasattr(inp, "fake_mode")
                        and inp.fake_mode is not current_fake_mode
                    )
                    else inp
                    for inp in example_inputs
                ]
            ascend_compilation_config = get_ascend_config().ascend_compilation_config
            assert hasattr(self, "vllm_config")
            compiled_fn, _ = npugraph_ex_compile(
                local_graph,
                local_inputs,
                {},
                self.vllm_config,
                ascend_compilation_config,
                compile_range,
                key,
                getattr(self, "cache_dir", None),
            )
            return compiled_fn

        # A handle is (key, None) when this graph was not persisted (e.g. a
        # concurrent compile lost the writer lock or the backend had no AOT entry
        # point). Recover the published artifact from the cache directory instead
        # of recompiling on every startup. This is read-only: a missing file
        # still falls back to a fresh compilation.
        if not path and key:
            cache_dir = getattr(self, "cache_dir", None)
            if cache_dir:
                path = os.path.join(cache_dir, key)

        # Previous cache paths may contain auxiliary graph code. Resolve only
        # artifacts published by the top-level AOT writer.
        py_code = None
        if path:
            path = os.path.join(os.path.dirname(path), f"{key}_aot_v1_{_artifact_signature(example_inputs)}")
            try:
                with open(path, encoding="utf-8") as cache_file:
                    py_code = cache_file.read()
            except FileNotFoundError:
                pass

        # Cache file may be absent when the graph was skipped at save time (e.g. it
        # contained Triton kernels whose kernel_side_table indices are process-local
        # and cannot be serialized).  Fall back to a fresh compilation so the Triton
        # kernels are properly registered in the current process.
        if not py_code:
            return recompile("file absent or not saved")

        # An artifact written by a different process cannot replay process-local
        # Triton kernel indices, even if it slipped through the writer-side guard.
        if "triton_kernel_wrapper" in py_code:
            return recompile("artifact contains Triton kernels")

        try:
            from npugraph_ex.npu_fx_compiler import _CompiledFxArtifacts, _CompiledFxGraph
        except ImportError:
            return recompile("npugraph_ex artifact API unavailable")

        artifacts = _CompiledFxArtifacts()
        artifacts.py_code = py_code
        logger.info("Loaded npugraph_ex compilation cache from %s", path)
        try:
            compiled_fn = cast(Callable[..., Any], _CompiledFxGraph.load_artifacts(artifacts))
        except Exception as error:
            # Never let a stale cache entry crash engine initialization.
            logger.warning("npugraph_ex cache replay failed for key %s: %s; recompiling", key, error)
            return recompile(f"replay failed: {error}")

        # The saved code was compiled from the graph after make_graph_return_tuple mutated it
        # to return a flat tuple. If the original graph didn't return a tuple, we need to
        # recreate the unflatten wrapper so callers receive the original output structure.
        if not graph_returns_tuple(graph):
            _inner_fn = compiled_fn

            def compiled_fn(*args, **kwargs):
                result = _inner_fn(*args, **kwargs)
                if isinstance(result, (tuple, list)) and len(result) == 1:
                    return result[0]
                return result

        return compiled_fn
