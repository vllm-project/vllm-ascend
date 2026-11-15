Loading safetensors checkpoint shards:  89% Completed | 39/44 [00:25<00:03,  1.53it/s]
Loading safetensors checkpoint shards:  91% Completed | 40/44 [00:26<00:02,  1.53it/s]
Loading safetensors checkpoint shards:  93% Completed | 41/44 [00:26<00:02,  1.48it/s]
Loading safetensors checkpoint shards:  95% Completed | 42/44 [00:27<00:01,  1.46it/s]
Loading safetensors checkpoint shards:  98% Completed | 43/44 [00:28<00:00,  1.51it/s]
Loading safetensors checkpoint shards: 100% Completed | 44/44 [00:28<00:00,  1.78it/s]
Loading safetensors checkpoint shards: 100% Completed | 44/44 [00:28<00:00,  1.55it/s]
(Worker_TP0_EP0 pid=72698) 
(Worker_TP0_EP0 pid=72698) INFO 11-15 22:23:15 [default_loader.py:430] Loading weights took 28.51 seconds
(Worker_TP0_EP0 pid=72698) INFO 11-15 22:23:25 [model_runner.py:428] Model loading took 24.44 GiB memory and 44.255931 seconds
(Worker_TP1_EP1 pid=72699) INFO 11-15 22:23:26 [model_runner.py:428] Model loading took 24.51 GiB memory and 44.781484 seconds
(Worker_TP3_EP3 pid=72701) INFO 11-15 22:23:27 [model_runner.py:428] Model loading took 24.34 GiB memory and 46.003981 seconds
(Worker_TP2_EP2 pid=72700) INFO 11-15 22:23:27 [model_runner.py:428] Model loading took 24.56 GiB memory and 46.246207 seconds
(EngineCore pid=72660) INFO 11-15 22:23:27 [utils.py:320] Using LBNHC KV cache layout.
(Worker_TP0_EP0 pid=72698) INFO 11-15 22:23:31 [graph_memory.py:139] Profiling GS32 decode graph memory with temporary KV before automatic KV allocation.
(Worker_TP1_EP1 pid=72699) INFO 11-15 22:23:31 [graph_memory.py:139] Profiling GS32 decode graph memory with temporary KV before automatic KV allocation.
(Worker_TP2_EP2 pid=72700) INFO 11-15 22:23:31 [graph_memory.py:139] Profiling GS32 decode graph memory with temporary KV before automatic KV allocation.
(Worker_TP3_EP3 pid=72701) INFO 11-15 22:23:31 [graph_memory.py:139] Profiling GS32 decode graph memory with temporary KV before automatic KV allocation.
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055] WorkerProc hit an exception.
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055] Traceback (most recent call last):
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 1047, in _execute_worker_rpc
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     output = func(*args, **kwargs)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 626, in determine_available_memory
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     graph_memory = graph_profiler(self.model_runner)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 889, in profile_graph_memory_for_kv_cache
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return profile_gs32_graph_memory(self)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/graph_memory.py", line 145, in profile_gs32_graph_memory
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     with _isolated_capture_state(runner) as probe:
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 137, in __enter__
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return next(self.gen)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/graph_memory.py", line 83, in _isolated_capture_state
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     saved_capturing = _EXTRA_CTX.capturing
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]                       ^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py", line 488, in __getattr__
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     ctx = self._ctx()
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]           ^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py", line 484, in _ctx
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return get_forward_context()
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/forward_context.py", line 201, in get_forward_context
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     assert _forward_context is not None, (
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055] AssertionError: Forward context is not set. Please use `set_forward_context` to set the forward context.
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055] Traceback (most recent call last):
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 1047, in _execute_worker_rpc
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     output = func(*args, **kwargs)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]              ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 626, in determine_available_memory
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     graph_memory = graph_profiler(self.model_runner)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 889, in profile_graph_memory_for_kv_cache
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return profile_gs32_graph_memory(self)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_contextlib.py", line 124, in decorate_context
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/graph_memory.py", line 145, in profile_gs32_graph_memory
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     with _isolated_capture_state(runner) as probe:
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 137, in __enter__
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return next(self.gen)
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/graph_memory.py", line 83, in _isolated_capture_state
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     saved_capturing = _EXTRA_CTX.capturing
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]                       ^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py", line 488, in __getattr__
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     ctx = self._ctx()
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]           ^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/ascend_forward_context.py", line 484, in _ctx
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     return get_forward_context()
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/forward_context.py", line 201, in get_forward_context
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]     assert _forward_context is not None, (
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055] AssertionError: Forward context is not set. Please use `set_forward_context` to set the forward context.
(Worker_TP0_EP0 pid=72698) ERROR 11-15 22:23:32 [multiproc_executor.py:1055] 
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366] EngineCore failed to start.
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366] Traceback (most recent call last):
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1328, in run_engine_core
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     return func(*args, **kwargs)
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1085, in __init__
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     super().__init__(
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_profiling_chunk.py", line 198, in _patched_engine_core_init
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     original_init(self, *args, **kwargs)
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 145, in __init__
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     kv_cache_config = self._initialize_kv_caches(vllm_config)
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     return func(*args, **kwargs)
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 308, in _initialize_kv_caches
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     available_gpu_memory = self.model_executor.determine_available_memory()
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/abstract.py", line 149, in determine_available_memory
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     return self.collective_rpc("determine_available_memory")
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 448, in collective_rpc
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     return future if non_block else future.result()
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]                                     ^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 99, in result
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     return super().result()
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]            ^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/concurrent/futures/_base.py", line 449, in result
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     return self.__get_result()
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/concurrent/futures/_base.py", line 401, in __get_result
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     raise self._exception
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 103, in _wait_for_response
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     response = self.aggregate(self.get_response())
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]                               ^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 437, in get_response
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366]     raise RuntimeError(
(EngineCore pid=72660) ERROR 11-15 22:23:32 [core.py:1366] RuntimeError: Worker failed with error 'Forward context is not set. Please use `set_forward_context` to set the forward context.', please check the stack trace above for the root cause
(EngineCore pid=72660) ERROR 11-15 22:23:38 [multiproc_executor.py:314] Worker proc VllmWorker-0 died unexpectedly (exit code: None), shutting down executor.
(EngineCore pid=72660) INFO 11-15 22:23:38 [multiproc_executor.py:472] [shutdown] Executor: waiting for worker exit count=3
(EngineCore pid=72660) Process EngineCore:
(EngineCore pid=72660) Traceback (most recent call last):
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/multiprocessing/process.py", line 314, in _bootstrap
(EngineCore pid=72660)     self.run()
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/multiprocessing/process.py", line 108, in run
(EngineCore pid=72660)     self._target(*self._args, **self._kwargs)
(EngineCore pid=72660)   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_engine_core.py", line 56, in _run_engine_core_patch_func
(EngineCore pid=72660)     return _OriginalRunEngineCore(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)
(EngineCore pid=72660)            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1370, in run_engine_core
(EngineCore pid=72660)     raise e
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1328, in run_engine_core
(EngineCore pid=72660)     engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)
(EngineCore pid=72660)                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=72660)     return func(*args, **kwargs)
(EngineCore pid=72660)            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1085, in __init__
(EngineCore pid=72660)     super().__init__(
(EngineCore pid=72660)   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_profiling_chunk.py", line 198, in _patched_engine_core_init
(EngineCore pid=72660)     original_init(self, *args, **kwargs)
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 145, in __init__
(EngineCore pid=72660)     kv_cache_config = self._initialize_kv_caches(vllm_config)
(EngineCore pid=72660)                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=72660)     return func(*args, **kwargs)
(EngineCore pid=72660)            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 308, in _initialize_kv_caches
(EngineCore pid=72660)     available_gpu_memory = self.model_executor.determine_available_memory()
(EngineCore pid=72660)                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/abstract.py", line 149, in determine_available_memory
(EngineCore pid=72660)     return self.collective_rpc("determine_available_memory")
(EngineCore pid=72660)            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 448, in collective_rpc
(EngineCore pid=72660)     return future if non_block else future.result()
(EngineCore pid=72660)                                     ^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 99, in result
(EngineCore pid=72660)     return super().result()
(EngineCore pid=72660)            ^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/concurrent/futures/_base.py", line 449, in result
(EngineCore pid=72660)     return self.__get_result()
(EngineCore pid=72660)            ^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/concurrent/futures/_base.py", line 401, in __get_result
(EngineCore pid=72660)     raise self._exception
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 103, in _wait_for_response
(EngineCore pid=72660)     response = self.aggregate(self.get_response())
(EngineCore pid=72660)                               ^^^^^^^^^^^^^^^^^^^
(EngineCore pid=72660)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 437, in get_response
(EngineCore pid=72660)     raise RuntimeError(
(EngineCore pid=72660) RuntimeError: Worker failed with error 'Forward context is not set. Please use `set_forward_context` to set the forward context.', please check the stack trace above for the root cause
(EngineCore pid=72660) INFO 11-15 22:23:40 [multiproc_executor.py:479] [shutdown] Executor: all workers exited gracefully
(APIServer pid=72288) Traceback (most recent call last):
(APIServer pid=72288)   File "<frozen runpy>", line 198, in _run_module_as_main
(APIServer pid=72288)   File "<frozen runpy>", line 88, in _run_code
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/main.py", line 112, in <module>
(APIServer pid=72288)     main()
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/main.py", line 106, in main
(APIServer pid=72288)     args.dispatch_function(args)
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/serve.py", line 154, in cmd
(APIServer pid=72288)     uvloop.run(run_server(args))
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/uvloop/__init__.py", line 92, in run
(APIServer pid=72288)     return runner.run(wrapper())
(APIServer pid=72288)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/asyncio/runners.py", line 118, in run
(APIServer pid=72288)     return self._loop.run_until_complete(task)
(APIServer pid=72288)            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=72288)   File "uvloop/loop.pyx", line 1515, in uvloop.loop.Loop.run_until_complete
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/uvloop/__init__.py", line 48, in wrapper
(APIServer pid=72288)     return await main
(APIServer pid=72288)            ^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 176, in run_server
(APIServer pid=72288)     await run_server_worker(listen_address, sock, args, **uvicorn_kwargs)
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 190, in run_server_worker
(APIServer pid=72288)     async with build_async_engine_client(
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 210, in __aenter__
(APIServer pid=72288)     return await anext(self.gen)
(APIServer pid=72288)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 58, in build_async_engine_client
(APIServer pid=72288)     async with build_async_engine_client_from_engine_args(
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 210, in __aenter__
(APIServer pid=72288)     return await anext(self.gen)
(APIServer pid=72288)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 94, in build_async_engine_client_from_engine_args
(APIServer pid=72288)     async_llm = AsyncLLM.from_vllm_config(
(APIServer pid=72288)                 ^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/async_llm.py", line 235, in from_vllm_config
(APIServer pid=72288)     return cls(
(APIServer pid=72288)            ^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/async_llm.py", line 169, in __init__
(APIServer pid=72288)     self.engine_core = EngineCoreClient.make_async_mp_client(
(APIServer pid=72288)                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(APIServer pid=72288)     return func(*args, **kwargs)
(APIServer pid=72288)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 163, in make_async_mp_client
(APIServer pid=72288)     return AsyncMPClient(
(APIServer pid=72288)            ^^^^^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(APIServer pid=72288)     return func(*args, **kwargs)
(APIServer pid=72288)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 1060, in __init__
(APIServer pid=72288)     super().__init__(
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 656, in __init__
(APIServer pid=72288)     with launch_core_engines(
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 144, in __exit__
(APIServer pid=72288)     next(self.gen)
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/utils.py", line 1240, in launch_core_engines
(APIServer pid=72288)     wait_for_engine_startup(
(APIServer pid=72288)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/utils.py", line 1320, in wait_for_engine_startup
(APIServer pid=72288)     raise RuntimeError(
(APIServer pid=72288) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
(APIServer pid=72288) [ERROR] 2026-11-15-22:23:45 (PID:72288, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception
/usr/local/python3.11.10/lib/python3.11/multiprocessing/resource_tracker.py:254: UserWarning: resource_tracker: There appear to be 4 leaked shared_memory objects to clean up at shutdown
  warnings.warn('resource_tracker: There appear to be %d '
[root@controller vllm-ascend-vq2a8]# 