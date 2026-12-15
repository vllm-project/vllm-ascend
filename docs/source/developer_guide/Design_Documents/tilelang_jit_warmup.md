# TileLang JIT warmup on Ascend

This guide describes how to register and precompile TileLang kernels that use `@kernel_launcher` during vLLM Ascend startup on 950PR&950DT Products. Use this guide with the upstream [JIT Kernel Warmup guide](https://docs.vllm.ai/en/latest/contributing/jit_kernel_warmup/) and [Contributing TileLang operators](../contribution/contributing_tilelang_operators.md).

## Integration mechanism

| Component | Responsibility |
| --- | --- |
| vLLM `JitWarmupRegistry` | Collect registrations, expand compile keys, deduplicate them per wrapper, and invoke `compile_many` serially for non-Triton kernels. |
| vLLM `VllmTileLangJitKernel` | Reuse the declarative `@kernel_launcher` spec for compile-only warmup via `compile_tilelang`, populating TileLang's native `_kernel_cache`. |
| Ascend runner | Activate `jit_warmup_registry` during component initialization. |
| `AscendTileLangJitKernel` | Enforce single-device wrapper ownership and reject uncached compilation misses during ACL Graph capture. |
| Ascend `kernel_warmup()` | Prune non-Ascend registrations independently per backend (`HAS_TRITON`, `HAS_TILELANG`) and run `registry.warmup()` before graph capture. |

Register an `AscendTileLangJitKernel` instance inside the runner's active window. Registration outside a window is a no-op; `kernel_warmup()` removes registrations that do not belong to an available Ascend base class.

## Startup and execution flow

1. **Initialize and register.** The model runner activates `jit_warmup_registry` while constructing model layers, attention metadata builders, and KV-cache-dependent components. Each `register_warmup(...)` call records the wrapper and registration arguments without importing `tilelang` or compiling kernels.
2. **Run configured dummy inputs.** The worker (`vllm_ascend/worker/worker.py`) runs configured model dummy inputs before graph capture. A TileLang call here can compile a missing specialization outside graph capture and populate TileLang's call cache.
3. **Prune unavailable backends.** The worker calls `kernel_warmup(worker)` (`vllm_ascend/model_executor/warmup/kernel_warmup.py`). `_prune_unlaunchable_registrations()` retains `AscendTileLangJitKernel` instances whenever `HAS_TILELANG` is true (independent of `HAS_TRITON`) and drops foreign CUDA registrations.
4. **Compile required variants.** `registry.warmup()` expands each wrapper's `get_warmup_keys(...)`, deduplicates keys per wrapper, and compiles them serially via `compile_tilelang(jit_impl, *args, **kwargs)`. Compilation materializes the executable and inserts it into `jit_impl._kernel_cache` without allocating NPU buffers or launching the kernel.
5. **Capture and serve.** The worker captures ACL Graphs when enabled. During capture, `AscendTileLangJitKernel.launch()` verifies device ownership and confirms the specialization key already exists in `jit_impl._kernel_cache`, raising a `RuntimeError` on a miss instead of compiling inside capture.

`CompileKey` deduplicates warmup work; TileLang's native parsed argument key (`jit_impl.func.parse_args(...)`) governs runtime `_kernel_cache` reuse.

## Integration steps

### 1. Define the warmup domain

List the supported dtypes, shapes, strides, tiling parameters, optional arguments, and compiler options that alter generated code. Keep request counts and token rows as runtime arguments when supported; otherwise enumerate the bounded compile-key set covering all reachable ACL Graph buckets. See [JIT specialization and recompilation](../contribution/contributing_tilelang_operators.md#jit-specialization-and-recompilation).

### 2. Implement the Ascend wrapper

Derive the wrapper from `AscendTileLangJitKernel` (`vllm_ascend/ops/tilelang/ascend_jit_warmup.py`) and implement:

| Member | Requirement |
| --- | --- |
| `kernel(*kernel_args)` | Return the TileLang JIT implementation (`@tilelang.jit(target="ascend", execution_backend="tvm_ffi", ...)`). Import `tilelang` lazily inside this method and cache the JIT object on the wrapper so `_kernel_cache` is reused across warmup and runtime. |
| `get_warmup_keys(*args, **kwargs)` | Return the compile keys to precompile for the registered configuration. |
| `warmup_inputs(compile_key)` | Return a dict of `__call__` arguments using `TileLangWarmupTensor` / `make_tilelang_warmup_tensor(...)` for tensor inputs, with no device allocation or kernel launch. |
| `__call__(...)` | Decorate with `@kernel_launcher` from `vllm.model_executor.warmup.jit_warmup_tilelang_helper`; return `(kernel_args, launch_args)` (optionally followed by `launch_kwargs` and `output`). |

Use `HAS_TILELANG` from `vllm_ascend.ops.tilelang` for package detection without importing the compiler, and gate hardware eligibility separately (for example via `is_950()`).

### 3. Connect runtime calls, streams, and workspaces

- Create one wrapper per worker device and reuse the same wrapper instance for registration and runtime calls.
- TileLang's TVM FFI adapter installs the PyTorch NPU stream callback automatically and launches on the current PyTorch NPU stream.
- Allocate persistent scratchpad or output buffers through `current_workspace_manager()` before memory profiling and ACL Graph capture so buffer addresses remain stable across graph replay.
- For operators exposed through `@torch.library.custom_op`, provide matching FakeTensor and `mutates_args` declarations for `torch.compile`.

### 4. Register in the selected component

Place `register_warmup(...)` in the initialization path of the component that selects and owns the operator:

| Operator owner | Where to register |
| --- | --- |
| Model layer | Register in the layer's `__init__`, while `NPUModelRunner.load_model()` holds the upstream `jit_warmup_registry` window open. |
| Attention / metadata builder | Register in the metadata builder's `__init__` (inside `NPUModelRunner.initialize_kv_cache()`'s active registry window). |
| Cache-dependent layouts | Register inside `kernel_warmup()` with `with registry.activate():` if compile keys depend on final allocated KV-cache strides or block-table widths. |

If a new initialization path runs outside an active window, enclose it in `with runner.jit_warmup_registry.activate():`. Ordinary component registration does not call `registry.warmup()` directly; the worker owns compilation timing.

## Example: CopyKernel

`CopyKernel` in `tests/e2e/pull_request/one_card/test_tilelang_a5.py` illustrates the minimal Ascend wrapper contract:

```python
import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import (
    kernel_launcher,
    make_tilelang_warmup_tensor,
)

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel


class CopyKernel(AscendTileLangJitKernel[tuple[int, str]]):
    """Minimal Ascend TileLang wrapper contract keyed by (numel, dtype_name)."""

    def __init__(self):
        super().__init__()
        # Reuse each @tilelang.jit instance so runtime can access the
        # _kernel_cache populated during warmup.
        self._jit_impls = {}

    def get_warmup_keys(self, keys):
        # Return the list of (numel, dtype_name) compile keys to precompile.
        return keys

    def warmup_inputs(self, compile_key):
        # Build lightweight warmup tensors with no NPU allocation.
        numel, dtype = compile_key
        tensor = make_tilelang_warmup_tensor(getattr(torch, dtype), numel)
        return {"source": tensor, "destination": tensor}

    @kernel_launcher
    def __call__(self, source, destination):
        # Derive the key from either warmup descriptors or runtime tensors.
        # During warmup, @kernel_launcher checks it against the registered key.
        key = source.shape[0], str(source.dtype).removeprefix("torch.")
        return (key,), (source, destination)

    def kernel(self, compile_key):
        if compile_key in self._jit_impls:
            return self._jit_impls[compile_key]
        # Import tilelang lazily so module import does not pull in the compiler.
        import tilelang
        import tilelang.ascend.language as T

        numel, dtype = compile_key
        block_size = 128  # Elements processed per block.

        @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
        def copy(
            source: T.Tensor((numel,), dtype),
            destination: T.Tensor((numel,), dtype),
        ):
            with T.Kernel(T.ceildiv(numel, block_size)) as block, T.SimtVF(threads=128):
                for index in T.Parallel(block_size):
                    offset = block * block_size + index
                    if offset < numel:  # Guard the tail block against out-of-bounds access.
                        destination[offset] = source[offset]

        self._jit_impls[compile_key] = copy
        return copy
```

Use the runner's `jit_warmup_registry` to register the two BF16 sizes. After the worker warms the registry, call the same wrapper with matching tensors.

```python
kernel = CopyKernel()
registry = runner.jit_warmup_registry
with registry.activate():
    kernel.register_warmup([(128, "bfloat16"), (256, "bfloat16")])
# Worker executes kernel_warmup(worker) -> registry.warmup() before graph capture.
kernel(source, destination)
```

## Validation

- Verify warmup key expansion, capture-miss rejection, single-device ownership, backend filtering (`HAS_TRITON` / `HAS_TILELANG` combinations), and lazy package detection with CPU unit tests under `tests/ut/model_executor/warmup/`:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/model_executor/warmup/test_jit_warmup_tilelang.py tests/ut/model_executor/warmup/test_kernel_warmup.py
```

- On 950PR&950DT Products, run the infrastructure integration smoke test covering compilation, cache reuse, persistent workspace, non-default streams, ACL Graph replay, and `torch.compile` FakeTensor integration:

```bash
pytest -q tests/e2e/pull_request/one_card/test_tilelang_a5.py
```

- For production operators, follow the [TileLang testing guidance](../contribution/contributing_tilelang_operators.md#testing) and place single-card NPU accuracy tests under `tests/e2e/nightly/single_node/ops/tilelang/`. Verify cold compilation and second-process persistent-cache reuse when changing compiler integration or dependencies.

## Configuration and troubleshooting

| Setting | Behavior |
| --- | --- |
| `kernel_config.enable_jit_warmup` | Enables `kernel_warmup()` registry compilation; defaults to `True`. When `False`, the worker skips registry compilation. Kernel calls in dummy runs can still compile lazily. |
| `HAS_TILELANG` (`vllm_ascend.ops.tilelang`) | Package availability probe via `find_spec("tilelang")` without importing the compiler; controls whether `AscendTileLangJitKernel` registrations are retained by `kernel_warmup()`. |

`JitWarmupRegistry.warmup()` compiles `VllmTileLangJitKernel` subclasses serially rather than through the Triton thread pool.

### Common symptoms

The table below lists common TileLang JIT warmup issues during startup, ACL Graph capture, and serving, along with what to check first:

| Symptom | Check |
| --- | --- |
| Empty registry warning at startup | Confirm `register_warmup(...)` ran inside an active `jit_warmup_registry` window and the wrapper subclasses `AscendTileLangJitKernel`. |
| `TileLang specialization was not warmed before ACL Graph capture.` | Warmup key space missed a runtime dtype, stride, shape, or tuning bucket, or `kernel()` returned a fresh `@tilelang.jit` object whose `_kernel_cache` was empty. |
| `Use a separate TileLang kernel wrapper for each NPU worker device.` | Do not share one wrapper instance across multiple NPU devices in the same process. |
| `TileLang warmup inputs produced a different compile key` | Ensure `warmup_inputs(compile_key)` reproduces the exact `kernel_args` returned by `@kernel_launcher __call__`. |
| Compilation during serving | Inspect `jit_impl.func.parse_args(...)` keys for unaligned strides, unexpected shapes, or missing graph buckets. |
