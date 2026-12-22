# TileLang JIT warmup on Ascend

This guide describes how to register and precompile TileLang kernels during vLLM Ascend startup on 950PR&950DT Products. Use this guide with the upstream [JIT Kernel Warmup guide](https://docs.vllm.ai/en/latest/contributing/jit_kernel_warmup/) and [Contributing TileLang operators](../contribution/contributing_tilelang_operators.md).

## Integration mechanism

| Component | Responsibility |
| --- | --- |
| vLLM `JitWarmupRegistry` | Collect registrations, expand compile keys, deduplicate them per wrapper, and invoke `compile_many` serially for non-Triton kernels. |
| vLLM `VllmTileLangJitKernel` | For `@tilelang.jit` wrappers, reuse the `@kernel_launcher` spec for compile-only warmup via `compile_tilelang` and populate the JIT object's native `_kernel_cache`. |
| Ascend runner | Activate `jit_warmup_registry` during component initialization. |
| `AscendTileLangJitKernel` | Check device ownership on every `launch()` call and reject cache misses during ACL Graph capture. |
| Ascend `kernel_warmup()` | Prune non-Ascend registrations independently per backend (`HAS_TRITON`, `HAS_TILELANG`) and run `registry.warmup()` before graph capture. |

The flow below describes the upstream TileLang launcher. For wrappers that compile a PrimFunc directly or load an external cache, see [Custom launchers and caches](#custom-launchers-and-caches).

## Startup and execution flow

1. **Initialize and register.** The model runner activates `jit_warmup_registry` while constructing model layers, attention metadata builders, and KV-cache-dependent components. Each `register_warmup(...)` call records a wrapper and its arguments in the active registry. A call outside an active window has no effect.
2. **Run configured dummy inputs.** In `NPUWorker.compile_or_warm_up_model()`, configured model dummy runs execute before `kernel_warmup()`. While a lazy JIT call can populate the call cache here, a wrapper that requires a warmed key may decline the call, and dummy runs may still skip branches exercised by real batches.
3. **Prune unavailable backends.** The worker calls `kernel_warmup(worker)` (`vllm_ascend/model_executor/warmup/kernel_warmup.py`). `_prune_unlaunchable_registrations()` retains `AscendTileLangJitKernel` instances whenever `HAS_TILELANG` is true (independent of `HAS_TRITON`) and drops foreign CUDA registrations.
4. **Compile required variants.** The registry expands `get_warmup_keys(...)` once per distinct registration on a wrapper and calls `compile_many` on its unique keys. The default TileLang helper compiles serially, using `warmup_inputs(key)` and the same launcher as runtime. It can build or load an executable without allocating input storage or running the operator.
5. **Capture and serve.** The worker captures ACL Graphs when enabled. During capture, `AscendTileLangJitKernel.launch()` verifies device ownership and confirms the specialization key already exists in `jit_impl._kernel_cache`, raising a `RuntimeError` on a miss instead of compiling inside capture.

### Cache identity

The registry deduplicates `(wrapper, CompileKey)` pairs. With the standard launcher, the wrapper selects a JIT object for the implementation. TileLang then looks up an executable on that object using the native key derived from its launch arguments. Several compile keys can use one JIT object.

For `@tilelang.jit`, create one JIT object per implementation on each worker device and reuse it during warmup and execution. Creating a decorated function on every call to `kernel(...)` loses the warmed cache. When shape or dtype only specializes the same implementation, pass it as a JIT argument and let TileLang cache the resulting executables.

The [upstream helper](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/warmup/jit_warmup_tilelang_helper.py) stores the compiled executable under the native key returned by `jit_impl.func.parse_args(...)`, and the Ascend capture check looks up that key on the same JIT object (including tuning arguments). A persistent artifact can shorten startup in a fresh process, but that process still needs to populate its own call cache before capture.

## Integration steps

### 1. Define the warmup domain

Derive keys from the same `dispatch(...)` that selects the runtime specialization, keeping only inputs that change the generated program or compiler settings for this wrapper. For a fixed layout, check that every graph bucket maps to a warmed key (which may be shared across buckets) or a documented fallback. See [JIT specialization and recompilation](../contribution/contributing_tilelang_operators.md#jit-specialization-and-recompilation).

### 2. Implement the Ascend wrapper

For registry warmup, derive the wrapper from `AscendTileLangJitKernel` (`vllm_ascend/ops/tilelang/ascend_jit_warmup.py`). The table describes the standard `@tilelang.jit` launcher. For explicit `tilelang.compile(...)` calls, see [Custom launchers and caches](#custom-launchers-and-caches).

| Member | Requirement |
| --- | --- |
| `dispatch(...)` | Map one runtime choice to a hashable `CompileKey`. |
| `get_warmup_keys(...)` | Pass the supported input choices to `_trace_dispatch(self.dispatch)` to enumerate distinct compile keys. |
| `kernel(*kernel_args)` | Return the selected `@tilelang.jit(target="ascend", execution_backend="tvm_ffi", ...)` object. Retain it across calls. |
| `warmup_inputs(compile_key)` | Reconstruct the keyword arguments to `__call__`. For tensor arguments use `make_tilelang_warmup_tensor(...)` with representative shape, dtype and strides. |
| `__call__(...)` | Use `@kernel_launcher` from `vllm.model_executor.warmup.jit_warmup_tilelang_helper`. Return `(kernel_args, launch_args)`, optionally followed by `launch_kwargs` and `output`. |

Use `HAS_TILELANG` from `vllm_ascend.ops.tilelang` for package detection without importing the compiler, and gate hardware eligibility separately before registering the selected wrapper.

#### Launcher forms

The launcher evaluates `kernel(*kernel_args)` to select a JIT object, then passes `launch_args` and optional `launch_kwargs` to it. Choose `kernel_args` according to how the implementation is selected.

| Implementation selection | `kernel_args` | What to verify |
| --- | --- | --- |
| One implementation handles all supported inputs | `()` | `kernel()` returns the same object. Check that the native arguments reproduce the warmed entries. |
| The key selects among distinct implementations | `(key,)` | `kernel(key)` selects an existing object. During warmup the decorator also checks that `key` equals the registered key. |

For example, [upstream vLLM's prenorm GEMM](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/mhc/tilelang_kernels.py) selects one of two existing kernels using `compile_key.use_block_m`. Other fields can still specialize the selected kernel. The launcher accepts both forms independently of whether the JIT object takes tensors or returns an executable.

The [copy example](#example-copykernel) passes tensors to an eager JIT function. The following example uses a lazy factory. Both use `kernel()` because each wrapper has one implementation.

Consider a factory that specializes on `(scale, head_tile)` for a query with 64 heads. Its executable takes `(query, output, blocks)` and processes tasks in a grid-stride loop. Each task handles one row and one group of heads. The wrapper chooses the smallest tile that fits all tasks in one wave. For larger batches it uses all 64 heads per task and caps the grid at the device's block limit.

The following excerpt assumes the operator has already checked the layout, a positive row count and a device with at least four available blocks. The component passes the same factory JIT object for warmup and execution.

```python
from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import TileLangLaunchSpec, kernel_launcher

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel


class HeadTileKernel(AscendTileLangJitKernel["HeadTileKernel.CompileKey"]):
    HEADS = 64
    HEAD_TILES = (16, 32, HEADS)

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        scale: float
        head_tile: int

    def __init__(self, factory: Any, max_blocks: int) -> None:
        super().__init__()
        self._factory = factory
        self.max_blocks = max_blocks

    def dispatch(self, *, scale: float, head_tile: int) -> CompileKey:
        return self.CompileKey(scale=scale, head_tile=head_tile)

    def get_warmup_keys(self, scale: float) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(scale=scale, head_tile=self.HEAD_TILES)

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, CompileKey]:
        return {"key": compile_key}

    def kernel(self) -> Any:
        return self._factory

    @kernel_launcher
    def __call__(self, key: CompileKey) -> TileLangLaunchSpec:
        return (), (key.scale, key.head_tile)

    def _launch_shape(self, rows: int) -> tuple[int, int]:
        for tile in self.HEAD_TILES:
            tasks = rows * (self.HEADS // tile)
            if tasks <= self.max_blocks:
                return tile, tasks
        return self.HEADS, self.max_blocks

    def run(self, query: torch.Tensor, output: torch.Tensor, scale: float) -> None:
        head_tile, blocks = self._launch_shape(query.shape[0])
        key = self.dispatch(scale=scale, head_tile=head_tile)
        executable = self(key)
        executable(query, output, blocks)
```

Register each model scale with `kernel.register_warmup(scale=scale)` inside the active registry window. Each scale produces three keys. With 28 available blocks, seven rows use tile 16 and 28 blocks. Eight rows use tile 32 and 16 blocks. Both 15 and 37 rows use tile 64, with 15 and 28 blocks respectively. The last two calls reuse one executable for the same scale.

For this factory, verify that warmup and execution pass the same `(scale, head_tile)` pairs. A frozen dataclass also lets the upstream tracer inspect `CompileKey` fields when filtering warmup combinations with `_when`.

### 3. Connect runtime calls, streams, and workspaces

- Share the selected wrapper across equivalent layers on one device. Keep separate wrappers for different NPU devices and incompatible immutable layouts.
- TileLang's TVM FFI adapter launches on the current PyTorch NPU stream. Test non-default streams.
- Reserve persistent workspace through `current_workspace_manager()` before profiling. Retain the storage needed for replay and update batch-dependent metadata in place. Document when a caller must copy a borrowed output.
- Keep an existing CustomOp or attention boundary where it already covers the operation. For a new boundary, match the schema, FakeTensor behavior and mutation declarations to the implementation.

### 4. Register in the selected component

The component calls the [operator initializer](../contribution/contributing_tilelang_operators.md#operator-eligibility) when its configuration or cache layout is known. The operator can call `register_warmup(...)` inside that binding. Keep kernel-specific checks out of the generic worker. A disabled or unsupported implementation contributes no registrations.

| Operator owner | Where to register |
| --- | --- |
| Model layer | Register in the layer's `__init__`, while `NPUModelRunner.load_model()` holds the upstream `jit_warmup_registry` window open. |
| Attention / metadata builder | Register in the metadata builder's `__init__` (inside `NPUModelRunner.initialize_kv_cache()`'s active registry window). |
| Cache-dependent layouts | Register when the allocated cache is bound inside the runner's active KV initialization window. Use the actual strides and dtype. If a key becomes known only later, use the same registry's `activate()` around that initialization step before worker warmup. |

If a new initialization path runs outside an active window, enclose it in `with runner.jit_warmup_registry.activate():`. Let the worker call `kernel_warmup()` to compile registered keys. If a component explicitly warms a kernel outside this flow, document when and why it does so and how it handles disabled registry warmup.

### 5. Guard runtime dispatch and graph capture

Keep eligibility separate from `dispatch(...)`, which maps an admitted call to a compile key. The presence of a compiled key cannot establish that a particular cache view or batch is safe. An optional path that requires precompiled kernels should check for a cached specialization before launch and decline if it is absent; do not catch a launch failure and retry a stateful operation.

For a captured segment, Python dispatch normally runs at capture time, so replay with the same graph bucket must remain valid for every allowed change in metadata. If the choice can change within a bucket, select the path outside that segment, express the variation on device, or restrict capture to a compatible path.

## Custom launchers and caches

A lazy factory and an explicit call to `tilelang.compile` can both compile a `PrimFunc`. To verify reuse, follow a warmed key to the cache that serves the runtime call.

| Compilation path | Warmup and runtime lookup |
| --- | --- |
| Eager `@tilelang.jit` function | The standard launcher populates `jit_impl._kernel_cache`. With the same static arguments, real tensors must yield the same native key as the warmup descriptors. |
| Lazy `@tilelang.jit` factory | The factory body returns a `PrimFunc`. The decorated factory looks up the executable in its own `_kernel_cache` using the static arguments. In `HeadTileKernel`, `(scale, head_tile)` selects the executable and `(query, output, blocks)` runs it. |
| Explicit `tilelang.compile(prim_func, ...)` | The wrapper's `compile(key)` builds the `PrimFunc` from the key and immutable layout, then stores the executable for runtime lookup. When using [vLLM's `_get_or_compile(key)`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/warmup/jit_warmup.py), store it in `self._compiled_cache[key]`. |

For explicit compilation, implement `compile(key)` on the registered `AscendTileLangJitKernel` wrapper and reuse the inherited `warmup()` and `compile_many()` methods. The base class still requires `warmup_inputs(key)`. It can return `{}` when the override needs no launch arguments.

A wrapper that bypasses `AscendTileLangJitKernel.launch()` must check device ownership even on a cache hit. During ACL Graph capture, look up the executable without triggering compilation. For example, check `key in self._compiled_cache` before calling `_get_or_compile(key)`, which calls `compile(key)` on a miss. If the entry is absent, take a compatible fallback before any state changes or raise a clear error. Document whether the wrapper can compile on demand outside capture.

For an external cache, identify the variants the model can select and verify that the runtime loader can retrieve each required executable on the target device. Registry coverage alone cannot establish that the external cache contains those variants.

## Example: CopyKernel

`CopyKernel` in `tests/e2e/pull_request/ops/tilelang/test_tilelang_integration.py` illustrates the minimal Ascend wrapper contract. A contiguous vector copy uses the same indexing for every length. With 128 threads per block, 257 elements need three blocks and only the first thread of the last block writes a value. `T.dynamic` lets the grid and tail check use the actual length at launch. The element type changes the generated code, so FP16 and BF16 require two specializations of one JIT object.

This example assumes a worker has selected the device and verified TileLang support. Construct the wrapper once during worker-side initialization and share it across compatible callers. The wrapper defers the TileLang import until the first call to `kernel()` and reuses the resulting JIT object.

The caller supplies a validated upper bound on the vector length for the device's launch and indexing limits. At runtime, use separate source and destination buffers.

```python
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import (
    TileLangLaunchSpec,
    TileLangWarmupTensor,
    kernel_launcher,
    make_tilelang_warmup_tensor,
)

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel


def _make_copy_impl() -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def copy(source, destination, dtype: str):
        numel = T.dynamic("numel")
        source: T.Tensor((numel,), dtype)
        destination: T.Tensor((numel,), dtype)
        block_size = 128
        with T.Kernel(T.ceildiv(numel, block_size)) as block, T.SimtVF(threads=block_size):
            for index in T.Parallel(block_size):
                offset = block * block_size + index
                if offset < numel:
                    destination[offset] = source[offset]

    return copy


class CopyKernel(AscendTileLangJitKernel["CopyKernel.CompileKey"]):
    DTYPES = (torch.float16, torch.bfloat16)

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        dtype: torch.dtype

    def __init__(self, device: torch.device, max_numel: int) -> None:
        super().__init__()
        self.device = device
        self.max_numel = max_numel
        self._impl: Any = None

    def kernel(self) -> Any:
        if self._impl is None:
            self._impl = _make_copy_impl()
        return self._impl

    def dispatch(self, *, dtype: torch.dtype) -> CompileKey:
        return self.CompileKey(dtype=dtype)

    def get_warmup_keys(self) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(dtype=self.DTYPES)

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, TileLangWarmupTensor]:
        tensor = make_tilelang_warmup_tensor(compile_key.dtype, 1)
        return {"source": tensor, "destination": tensor}

    def copy_into(self, source: torch.Tensor, destination: torch.Tensor) -> None:
        if (
            source.device != self.device
            or destination.device != self.device
            or source.ndim != 1
            or not 0 < source.shape[0] <= self.max_numel
            or destination.shape != source.shape
            or source.dtype not in self.DTYPES
            or destination.dtype != source.dtype
            or not source.is_contiguous()
            or not destination.is_contiguous()
        ):
            destination.copy_(source)
            return
        self(source, destination)

    @kernel_launcher
    def __call__(
        self,
        source: torch.Tensor | TileLangWarmupTensor,
        destination: torch.Tensor | TileLangWarmupTensor,
    ) -> TileLangLaunchSpec:
        key = self.dispatch(dtype=source.dtype)
        dtype = str(key.dtype).removeprefix("torch.")
        return (), (source, destination, dtype)
```

Both arguments are contiguous vectors of the same dtype, so `warmup_inputs()` reuses the same one-element descriptor for `source` and `destination`. The descriptor allocates no storage. The explicit `dtype` argument selects the native specialization. The tensor length stays dynamic. The example uses `()` for `kernel_args` because every call goes to the same JIT object.

### Verify reuse and fallback

Run the two snippets in one file on an Ascend 950 worker with TileLang available. This standalone check uses its own registry. In production, register the wrapper in the runner's active window and let the worker run warmup.

```python
def check_copy() -> None:
    device = torch.device("npu", torch.npu.current_device())
    kernel = CopyKernel(device, max_numel=257)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        kernel.register_warmup()

    impl = kernel.kernel()
    assert len(set(kernel.get_warmup_keys())) == 2
    with patch.object(impl, "compile", wraps=impl.compile) as compile_jit:
        registry.warmup()
        assert compile_jit.call_count == 2

        for dtype in kernel.DTYPES:
            for size, stride in ((17, 1), (128, 1), (257, 1), (129, 1), (129, 2)):
                source = torch.randn(size * stride, device=device, dtype=dtype)[::stride]
                destination = torch.empty(size, device=device, dtype=dtype)
                with (
                    patch.object(kernel, "launch", wraps=kernel.launch) as launch,
                    patch.object(destination, "copy_", wraps=destination.copy_) as fallback,
                ):
                    kernel.copy_into(source, destination)
                if stride == 1:
                    launch.assert_called_once()
                    assert launch.call_args.args[0] is impl
                    fallback.assert_not_called()
                else:
                    launch.assert_not_called()
                    fallback.assert_called_once_with(source)
                assert compile_jit.call_count == 2
                torch.testing.assert_close(destination, source, rtol=0, atol=0)


check_copy()
```

The two 129-element calls isolate the layout check. The contiguous vector reuses the warmed executable. The strided view takes `Tensor.copy_` exactly once. The compile counter includes calls that load a persistent artifact. No runtime call should increase it.

The [Ascend integration test](https://github.com/vllm-project/vllm-ascend/blob/main/tests/e2e/pull_request/ops/tilelang/test_tilelang_integration.py) deliberately uses fixed lengths to exercise a capture miss. Here, changing length within the supported range does not create a new specialization. For a capture-miss test, omit a supported dtype from warmup and verify that the launcher rejects it during capture before writing the destination.

## Validation

- Verify warmup key expansion, capture-miss rejection, single-device ownership, backend filtering (`HAS_TRITON` / `HAS_TILELANG` combinations), and lazy package detection with CPU unit tests under `tests/ut/model_executor/warmup/`:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/model_executor/warmup/test_ascend_tilelang_jit_warmup.py tests/ut/model_executor/warmup/test_kernel_warmup.py
```

- On 950PR&950DT Products, run the infrastructure integration smoke test covering compilation, cache reuse, persistent workspace, non-default streams, ACL Graph replay, and `torch.compile` FakeTensor integration:

```bash
pytest -q tests/e2e/pull_request/ops/tilelang/test_tilelang_integration.py
```

- For production operators, follow the [TileLang testing guidance](../contribution/contributing_tilelang_operators.md#testing). In particular, verify that repeated registrations across equivalent layers yield the expected key set, count compile calls separately from real launches, and exercise cold keys, changed metadata, and replay with varying inputs. For a split graph, verify both the surrounding graph replays and the eager call between them; for compiler integration or dependency changes, verify cache reuse in a fresh process.

## Configuration and troubleshooting

| Setting | Behavior |
| --- | --- |
| `kernel_config.enable_jit_warmup` | Defaults to `True`. With `enforce_eager`, upstream normally disables JIT warmup unless fault tolerance is enabled, so check the effective worker value. When disabled, `kernel_warmup()` returns immediately, though other worker code can still import TileLang or compile lazily outside capture. |
| `HAS_TILELANG` (`vllm_ascend.ops.tilelang`) | Package availability probe via `find_spec("tilelang")` without importing the compiler; controls whether `AscendTileLangJitKernel` registrations are retained by `kernel_warmup()`. |

`JitWarmupRegistry.warmup()` compiles `VllmTileLangJitKernel` subclasses serially rather than through the Triton thread pool.

### Common symptoms

The table below lists common TileLang JIT warmup issues during startup, ACL Graph capture, and serving, along with what to check first:

| Symptom | Check |
| --- | --- |
| Empty registry warning at startup | Confirm `register_warmup(...)` ran inside an active `jit_warmup_registry` window and the wrapper subclasses `AscendTileLangJitKernel`. |
| `TileLang specialization was not warmed before ACL Graph capture.` | Warmup key space missed a runtime dtype, stride, shape, or tuning bucket, or `kernel()` returned a fresh `@tilelang.jit` object whose `_kernel_cache` was empty. |
| `Use a separate TileLang kernel wrapper for each NPU worker device.` | Do not share one wrapper instance across multiple NPU devices in the same process. |
| `TileLang warmup inputs produced a different compile key` | For `kernel_args == (key,)`, compare the key reconstructed from `warmup_inputs(key)` with the registered key. The decorator skips this comparison for `kernel_args == ()`. |
| Compilation during serving | Inspect `jit_impl.func.parse_args(...)` keys for unexpected shapes or strides. For [explicit compilation](#custom-launchers-and-caches), compare the runtime key with the wrapper's cached keys. Check for missing graph buckets in both cases. |
