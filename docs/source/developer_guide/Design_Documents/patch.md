# Patch in vLLM Ascend

vLLM Ascend is a platform plugin for vLLM. Due to the different release cycle of vLLM and vLLM Ascend and their hardware limitations, we need to patch some code in vLLM to make it compatible with vLLM Ascend.

In vLLM Ascend code, we provide a patch module `vllm_ascend/patch` to adapt to changes in vLLM.

## Principle

We should keep in mind that Patch is not the best way to make vLLM Ascend compatible. It's just a temporary solution. The best way is to contribute the change to vLLM to make it compatible with vLLM Ascend initially. In vLLM Ascend, we have the basic principle for Patch strategy:

1. Less is more. Please do not patch unless it's the only way currently.
2. Once a patch is added, it's required to describe the future plan for removing the patch.
3. Anytime, cleaning the patch code is welcome.

## How it works

In `vllm_ascend/patch`, you can see the code structure as follows:

```text
vllm_ascend/
└── patch/
    ├── platform/
    │   └── patch_xxx.py
    └── worker/
        └── patch_yyy.py
```

- **platform**: The patch code in this directory is for patching the code in vLLM Main process. It's called by `vllm_ascend/platform::NPUPlatform::pre_register_and_update` very early when vLLM is initialized.
    - For online mode, vLLM process calls the platform patch in `vllm/vllm/engine/arg_utils.py::AsyncEngineArgs.add_cli_args` when parsing the CLI args.
    - For offline mode, vLLM process calls the platform patch in `vllm/vllm/engine/arg_utils.py::EngineArgs.create_engine_config` when parsing the input parameters.
- **worker**: The patch code in this directory is for patching the code in vLLM worker process. It's called by `vllm_ascend/worker/worker::NPUWorker::__init__` when the vLLM Worker process is initialized.
    - For both online and offline mode, vLLM EngineCore process calls the worker patch in `vllm/vllm/worker/worker_base.py::WorkerWrapperBase.init_worker` when initializing the worker process.

## How to write a patch

Before writing a patch, following the principle above, we should patch the least code. If it's necessary, we can patch the code in either **platform** or **worker** folder. Here is an example to patch `distributed` module in vLLM.

1. Decide which version of vLLM we should patch. For example, after analysis, here we want to patch both `v0.10.0` and `main` of vLLM.
2. Decide which process we should patch. For example, here `distributed` belongs to the vLLM Main process, so we should patch `platform`.
3. Create the patch file in the right folder. The file should be named as `patch_{module_name}.py`. The example here is `vllm_ascend/patch/platform/patch_distributed.py`.
4. Write your patch code in the new file. Here is an example:

    ```python
    import vllm

    def patch_destroy_model_parallel():
        # your patch code
        ...

    vllm.distributed.parallel_state.destroy_model_parallel = patch_destroy_model_parallel
    ```

5. Import the patch file in `__init__.py`. In this example, add `import vllm_ascend.patch.platform.patch_distributed` into `vllm_ascend/patch/platform/__init__.py`.
6. Add the description of the patch in `vllm_ascend/patch/__init__.py`. The description format is as follows:

    ```python
    # ** File: <The patch file name> **
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    #   1. `<The target patch module in vLLM>`
    #    Why:
    #       <Describe the reason why we need to patch>
    #    How:
    #       <Describe the way to patch>
    #    Related PR (if no, explain why):
    #       <Add a link to the related PR in vLLM. If there is no related PR, explain why>
    #    Future Plan:
    #       <Describe the future plan to remove the patch>
    ```

7. Add the Unit Test and E2E Test. Any newly added code in vLLM Ascend should contain the Unit Test and E2E Test as well. You can find more details in [test guide](../contribution/testing.md).

## Limitations

1. In V1 Engine, vLLM starts three kinds of processes: Main process, EngineCore process and Worker process. Now vLLM Ascend can only patch the code in Main process and Worker process by default. If you want to patch the code running in EngineCore process, you should patch EngineCore process entirely during setup. Find the entire code in `vllm.v1.engine.core`. Please override `EngineCoreProc` and `DPEngineCoreProc` entirely.
2. If you are running edited vLLM code, the version of vLLM may be changed automatically. For example, if you run the edited vLLM based on v0.9.n, the version of vLLM may be changed to v0.9.nxxx. In this case, the patch for v0.9.n in vLLM Ascend would not work as expected, because vLLM Ascend can't distinguish the version of the vLLM you're using. In this case, you can set the environment variable `VLLM_VERSION` to specify the version of the vLLM you're using, and then the patch for that version (e.g., v0.9.n) should work.

## Released Kimi DSpark cache bridge

With vLLM 0.34, Kimi paired-cache layouts can use fixed-capacity draft
sliding-window pools without spending target full-history block IDs. Ascend-owned
configuration and tensor subclasses carry the allocator ranges and addressable
capacities through configuration copies and worker IPC. Worker views, zeroing,
and preemption use the same capacities. The native manager-config path retains
its existing allocation policy.

Two platform patches adapt the released Core interfaces without editing the
installed vLLM source files:

- `patch_independent_cache_planning.py` reserves fixed backing before deriving
  primary capacity. Its startup rewrite checks both source anchors and keeps an
  explicit block-count override in primary-pool units.
- `patch_decode_bench_connector.py` confines synthetic history fills to the
  request's allocated logical pages, including kernel-page subdivision and
  strided recurrent-state tuples. For Kimi DecodeBench loads, local reuse ends
  on a common scheduler boundary; mismatched recurrent checkpoints are dropped
  and a missing sliding window is covered by the external suffix. Other
  connectors keep their existing prefix lookup. Synthetic history remains a
  performance-testing facility, not an accuracy or real-PD validation.

These patches are installed only for vLLM 0.34. No configuration switch or
extra environment setting is needed. Remove the bridges when supported vLLM
releases provide fixed device-pool budgeting, per-tensor capacity metadata, and
safe request-owned DecodeBench restoration through native extension points.
Porting independent pools to the native manager-config API requires separate
validation.

An isolated CPU check can exercise the changed method bodies and the unmodified
vLLM 0.34 dataclasses without installing the complete engine:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python tests/standalone/kimi_cache_bridge_cpu.py \
    --vllm-source /path/to/vllm-v0.34.0
```

The script requires CPU PyTorch and pytest. It stubs framework/NPU plumbing,
checks the planner source contract, and runs the ownership, prefix-boundary,
budget, metadata-copy and context-weight restoration regressions. Add
`--baseline` to run the tuple-ownership cases against the original worker;
those cases are expected to fail. Normal Core integration and NPU tests remain
required before merging.
