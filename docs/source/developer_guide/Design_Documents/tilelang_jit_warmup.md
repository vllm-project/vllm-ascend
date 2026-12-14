# TileLang JIT warmup on Ascend

This guide describes how to register and precompile TileLang kernels during vLLM Ascend startup on 950PR&950DT Products. Use this guide with the upstream [JIT Kernel Warmup guide](https://docs.vllm.ai/en/latest/contributing/jit_kernel_warmup/) and [Contributing TileLang operators](../contribution/contributing_tilelang_operators.md).

## Integration mechanism

| Component | Responsibility |
| --- | --- |
| vLLM `JitWarmupRegistry` | Collect registrations, expand compile keys, deduplicate them per wrapper, and invoke `compile_many` serially for non-Triton kernels. |
| vLLM `VllmTileLangJitKernel` | For `@tilelang.jit` wrappers, reuse the `@kernel_launcher` spec for compile-only warmup via `compile_tilelang` and populate the JIT object's native `_kernel_cache`. |
| Ascend runner | Activate `jit_warmup_registry` during component initialization. |
| `AscendTileLangJitKernel` | Enforce single-device wrapper ownership and reject uncached compilation misses during ACL Graph capture. |
| Ascend `kernel_warmup()` | Prune non-Ascend registrations independently per backend (`HAS_TRITON`, `HAS_TILELANG`) and run `registry.warmup()` before graph capture. |

The flow below describes the upstream TileLang launcher. For wrappers that compile a PrimFunc directly or load an external cache, see [Custom launchers and caches](#custom-launchers-and-caches).

## Startup and execution flow

1. **Initialize and register.** The model runner activates `jit_warmup_registry` while constructing model layers, attention metadata builders, and KV-cache-dependent components. Each `register_warmup(...)` call records a wrapper and its arguments in the active registry. A call outside an active window has no effect.
2. **Run configured dummy inputs.** In `NPUWorker.compile_or_warm_up_model()`, configured model dummy runs precede `kernel_warmup()`. A lazy JIT call here can populate the call cache. A wrapper that requires a warmed key can decline the call. Dummy runs may skip branches used by real batches.
3. **Prune unavailable backends.** The worker calls `kernel_warmup(worker)` (`vllm_ascend/model_executor/warmup/kernel_warmup.py`). `_prune_unlaunchable_registrations()` retains `AscendTileLangJitKernel` instances whenever `HAS_TILELANG` is true (independent of `HAS_TRITON`) and drops foreign CUDA registrations.
4. **Compile required variants.** The registry expands `get_warmup_keys(...)` once per distinct registration on a wrapper and calls `compile_many` on its unique keys. The default TileLang helper compiles serially, using `warmup_inputs(key)` and the same launcher as runtime. It can build or load an executable without allocating input storage or running the operator.
5. **Capture and serve.** The worker captures ACL Graphs when enabled. During capture, `AscendTileLangJitKernel.launch()` verifies device ownership and confirms the specialization key already exists in `jit_impl._kernel_cache`, raising a `RuntimeError` on a miss instead of compiling inside capture.

### Cache identity

The registry deduplicates `(wrapper, CompileKey)` pairs. Equivalent layers sharing a wrapper benefit from that deduplication. Separate wrapper instances have separate registrations.

The [upstream helper](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/warmup/jit_warmup_tilelang_helper.py) stores the compiled executable under the native key returned by `jit_impl.func.parse_args(...)`. The Ascend capture check looks up that key on the same JIT object, including tuning arguments. A persistent artifact can shorten startup in a fresh process. The new process still needs its own populated call cache before capture.

## Integration steps

### 1. Define the warmup domain

Derive keys from the same `dispatch(...)` that selects the runtime specialization. A frozen key contains only inputs that change the generated program or compiler settings for this wrapper. For a fixed layout, check that every graph bucket maps to a warmed key or a documented fallback. Several buckets can use the same key. See [JIT specialization and recompilation](../contribution/contributing_tilelang_operators.md#jit-specialization-and-recompilation).

### 2. Implement the Ascend wrapper

Derive the wrapper from `AscendTileLangJitKernel` (`vllm_ascend/ops/tilelang/ascend_jit_warmup.py`) and implement:

| Member | Requirement |
| --- | --- |
| `dispatch(...)` | Map one runtime choice to a hashable `CompileKey`. |
| `get_warmup_keys(...)` | Expand representative choices through `_trace_dispatch(self.dispatch)`. Use explicit keys for a fixed list such as the copy example below. |
| `kernel(*kernel_args)` | Return the selected `@tilelang.jit(target="ascend", execution_backend="tvm_ffi", ...)` object. Retain it across calls. |
| `warmup_inputs(compile_key)` | Reconstruct the keyword arguments to `__call__`. For tensor arguments use `make_tilelang_warmup_tensor(...)` with representative shape, dtype and strides. |
| `__call__(...)` | Use `@kernel_launcher` from `vllm.model_executor.warmup.jit_warmup_tilelang_helper`. Return `(kernel_args, launch_args)`, optionally followed by `launch_kwargs` and `output`. |

Use `HAS_TILELANG` from `vllm_ascend.ops.tilelang` for package detection without importing the compiler, and gate hardware eligibility separately before registering the selected wrapper.

#### Launcher forms

`kernel_args` select the JIT object. `launch_args` are passed to that object. During warmup the upstream decorator accepts `kernel_args` equal to `(compile_key,)` or `()`.

- **Tensor arguments.** The [copy example](#example-copykernel) returns `(key,), (source, destination)`. Warmup substitutes tensor descriptors. The launcher checks the key derived from those descriptors against the registered key.
- **Lazy kernel factory.** A factory can take only static arguments and return a compiled callable. The launcher selects a single JIT object with `kernel()`, then passes the static fields to it. Call the returned executable with real tensors only at runtime.

For example, suppose a factory takes `(scale, head_tile)`. The owner supplies the JIT object and the finite set of supported head tiles. The factory declares the number of rows and the launch grid as runtime values.

```python
from typing import NamedTuple

from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel


class TileKey(NamedTuple):
    scale: float
    head_tile: int


class HeadTileKernel(AscendTileLangJitKernel[TileKey]):
    CompileKey = TileKey

    def __init__(self, factory, head_tiles):
        super().__init__()
        self._factory = factory
        self.head_tiles = tuple(head_tiles)

    def dispatch(self, *, scale, head_tile):
        return self.CompileKey(scale=scale, head_tile=head_tile)

    def get_warmup_keys(self, scale):
        return self._trace_dispatch(self.dispatch)(scale=scale, head_tile=self.head_tiles)

    def warmup_inputs(self, compile_key):
        return {"key": compile_key}

    def kernel(self):
        return self._factory

    @kernel_launcher
    def __call__(self, key):
        return (), (key.scale, key.head_tile)
```

For a fixed scale and head tiles `(16, 32, 64)`, warmup yields three keys regardless of how many row counts the scheduler admits. At runtime the owner selects a tile, calls `self.dispatch(...)` and obtains the executable with `self(key)`. Passing `()` for `kernel_args` skips the comparison with the registered key. Test that the native arguments for every runtime choice match the warmed entries.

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

Keep eligibility separate from `dispatch(...)`, which maps an admitted call to a compile key. The presence of a compiled key cannot establish that a particular cache view or batch is safe. An optional path that requires precompiled kernels should check for a cached specialization before launch and decline if it is absent. Do not catch a launch failure and retry a stateful operation.

For a captured segment, Python dispatch normally runs at capture time. A replay with the same graph bucket must remain valid for every allowed change in metadata. If the choice can change within a bucket, select the path outside that segment, express the variation on device or restrict capture to a compatible path.

## Custom launchers and caches

A wrapper that compiles an explicit PrimFunc can still register warmup keys. If it bypasses `AscendTileLangJitKernel.launch()`, the wrapper must check device ownership and look up the executable before launch. During ACL Graph capture, a miss must take a compatible fallback before any state changes or raise a clear error. Document whether the wrapper can compile on demand outside capture.

For an external cache, identify the variants the model can select and verify that the runtime loader can retrieve each required executable on the target device. Registry coverage alone cannot establish that the external cache contains those variants.

## Example: CopyKernel

`CopyKernel` in `tests/e2e/pull_request/one_card/test_tilelang_integration.py` illustrates the minimal Ascend wrapper contract:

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

Register inside the runner window and call the same wrapper at runtime:

```python
with registry.activate():
    kernel.register_warmup([(128, "bfloat16"), (256, "bfloat16")])
# Worker executes kernel_warmup(worker) -> registry.warmup() before graph capture.
kernel(source, destination)
```

## Validation

- Verify warmup key expansion, capture-miss rejection, single-device ownership, backend filtering (`HAS_TRITON` / `HAS_TILELANG` combinations), and lazy package detection with CPU unit tests under `tests/ut/model_executor/warmup/`:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/model_executor/warmup/test_ascend_tilelang_jit_warmup.py tests/ut/model_executor/warmup/test_kernel_warmup.py
```

- On 950PR&950DT Products, run the infrastructure integration smoke test covering compilation, cache reuse, persistent workspace, non-default streams, ACL Graph replay, and `torch.compile` FakeTensor integration:

```bash
pytest -q tests/e2e/pull_request/one_card/test_tilelang_integration.py
```

- For production operators, follow the [TileLang testing guidance](../contribution/contributing_tilelang_operators.md#testing). Check that repeated registrations across equivalent layers produce the expected key set. Count compile calls separately from real launches. Exercise cold keys, changed metadata and replay with different inputs. For a split graph, verify both the surrounding graph replays and the eager call between them. For compiler integration or dependency changes, verify reuse in a fresh process.

## Configuration and troubleshooting

| Setting | Behavior |
| --- | --- |
| `kernel_config.enable_jit_warmup` | Defaults to `True`. With `enforce_eager`, upstream normally disables JIT warmup unless fault tolerance is enabled. Check the effective worker value. When disabled, `kernel_warmup()` returns immediately. Other worker code can still import TileLang or compile lazily outside capture. |
| `HAS_TILELANG` (`vllm_ascend.ops.tilelang`) | Package availability probe via `find_spec("tilelang")` without importing the compiler; controls whether `AscendTileLangJitKernel` registrations are retained by `kernel_warmup()`. |

`JitWarmupRegistry.warmup()` compiles `VllmTileLangJitKernel` subclasses serially rather than through the Triton thread pool.

### Common symptoms

The table below lists common TileLang JIT warmup issues during startup, ACL Graph capture, and serving, along with what to check first:

| Symptom | Check |
| --- | --- |
| Empty registry warning at startup | Confirm `register_warmup(...)` ran inside an active `jit_warmup_registry` window and the wrapper subclasses `AscendTileLangJitKernel`. |
| `TileLang specialization was not warmed before ACL Graph capture.` | Warmup key space missed a runtime dtype, stride, shape, or tuning bucket, or `kernel()` returned a fresh `@tilelang.jit` object whose `_kernel_cache` was empty. |
| `Use a separate TileLang kernel wrapper for each NPU worker device.` | Do not share one wrapper instance across multiple NPU devices in the same process. |
| `TileLang warmup inputs produced a different compile key` | For a keyed launcher, check that `warmup_inputs(key)` leads to `kernel_args == (key,)`. For a factory using `kernel_args == ()`, inspect the actual static arguments and native cache entries. |
| Compilation during serving | Inspect `jit_impl.func.parse_args(...)` keys for unaligned strides, unexpected shapes, or missing graph buckets. |
