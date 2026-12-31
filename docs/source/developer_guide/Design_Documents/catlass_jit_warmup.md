# CATLASS JIT warmup on Ascend

External packages provide the CATLASS DSL kernels. When `kernel_config.enable_jit_warmup` is enabled, the worker uses vLLM's `JitWarmupRegistry` to prepare registered kernels before ACL Graph capture. Each worker builds its own executors and can reuse compiled binaries from a shared disk cache.

## Register an existing kernel for warmup

1. Check device support and resolve the operator's dependencies. `HAS_CATLASS` only checks whether Python can find the package. Call `ensure_catlass_compile_lock()` from `vllm_ascend.ops.catlass.compile_lock` when the shared DSL entry point initializes, before selecting individual operators.
2. Derive a wrapper from `AscendCatlassJitKernel` in `vllm_ascend.ops.catlass.ascend_jit_warmup`. Use one instance per worker device.
3. Call `wrapper.register_warmup(...)` while the runner's registry is active. Keep registration outside cached import helpers so each runner registers its own kernels.
4. Implement `get_warmup_keys(...)` to return one hashable key per required specialization. Include compile-time constants and layout choices. Omit lengths, addresses and launch grids when the compiled program accepts them at runtime.
5. Implement `compile_kernel(key)` to populate the cache used by the runtime operator without launching the kernel. The registry deduplicates keys per wrapper and compiles them serially.

## Prepare for graph capture

Warmup runs before a request supplies real tensors. Derive each specialization from the operator's input requirements and the runner configuration. For example, if the cache key includes dtype and contiguity, temporary tensors must match both properties. If the operator accepts multiple layouts, prepare each reachable layout or normalize the inputs before launch.

If an executor needs live buffer addresses, bind them in an eager run before capture. Keep the buffers and executor alive for graph replay. The compile guard rejects attempts to compile during capture.

## Sharing a compilation cache

CATLASS 2.3 compiles directly in the directory named by its disk cache key. The guard applies to all operators in the process that compile through `catlass.execution._compile_kernel`, including operators without warmup registrations and eager compilation when warmup is disabled. Workers sharing a cache must use a filesystem that supports cross-process `flock` on directories.

After CATLASS lowers a kernel and computes the key, the worker takes an exclusive lock on that directory. It holds the lock through the cache lookup and any compilation and manifest write. Workers preparing different keys can proceed independently. A waiting worker reuses the completed binary and builds its own executor. A new process may therefore call `tla.compile` even on a disk cache hit. Calls that already have an executor bypass the lock.

The OS releases the lock when the worker closes the descriptor or exits. After 900 seconds of contention the waiter reports the affected directory. For CATLASS 2.3.0, a malformed JSON manifest or incomplete artifacts in the known cache layout trigger a rebuild under the lock. CATLASS handles other layouts and versions. Leave the cache directory in place while workers use it. Disabling the CATLASS cache or forcing compilation still permits repeated builds.

## Validation

Run the CPU tests with the repository's NPU mocks.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
    tests/ut/model_executor/warmup/test_ascend_catlass_jit_warmup.py \
    tests/ut/model_executor/warmup/test_catlass_compile_lock.py
```

Start multiple workers with an empty shared cache and count `hivmc-a5` invocations by output directory. Expect one build per key with caching enabled and no builds when restarting with the same keys. Repeat with warmup disabled to exercise first use.

On an NPU, check that each selected specialization is ready before capture. Run the same keys with live inputs and verify that the compiler call count stays unchanged. Compare graph replay outputs with eager execution.
