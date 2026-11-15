[Gloo] Rank 0 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
(Worker pid=44371) INFO 11-15 10:31:44 [parallel_state.py:2267] rank 0 in world size 4 is assigned as DP rank 0, PP rank 0, PCP rank 0, TP rank 0, ETP rank 0, EP rank 0, EPLB rank N/A
[Gloo] Rank 1 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 3 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 2 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 2 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
(Worker pid=44373) WARNING 11-15 10:31:44 [worker.py:507] npu model runner v2 is in developing, some features doesn't work for now.
[Gloo] Rank 0 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 3 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
[Gloo] Rank 1 is connected to 3 peer ranks. Expected number of connected peer ranks is : 3
(Worker pid=44372) WARNING 11-15 10:31:44 [worker.py:507] npu model runner v2 is in developing, some features doesn't work for now.
(Worker pid=44371) WARNING 11-15 10:31:44 [worker.py:507] npu model runner v2 is in developing, some features doesn't work for now.
(Worker pid=44374) WARNING 11-15 10:31:44 [worker.py:507] npu model runner v2 is in developing, some features doesn't work for now.
(Worker pid=44371) INFO 11-15 10:31:44 [utils.py:171] Wrapping torch.cuda with torch.npu.
(Worker pid=44373) INFO 11-15 10:31:44 [ascend_config.py:332] Dynamic EPLB is False
(Worker pid=44373) INFO 11-15 10:31:44 [ascend_config.py:333] The number of redundant experts is 0
(Worker pid=44371) INFO 11-15 10:31:44 [ascend_config.py:332] Dynamic EPLB is False
(Worker pid=44371) INFO 11-15 10:31:44 [ascend_config.py:333] The number of redundant experts is 0
(Worker pid=44372) INFO 11-15 10:31:44 [ascend_config.py:332] Dynamic EPLB is False
(Worker pid=44372) INFO 11-15 10:31:44 [ascend_config.py:333] The number of redundant experts is 0
(Worker pid=44374) INFO 11-15 10:31:44 [ascend_config.py:332] Dynamic EPLB is False
(Worker pid=44374) INFO 11-15 10:31:44 [ascend_config.py:333] The number of redundant experts is 0
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:45 [model_runner.py:396] Loading model from scratch...
(Worker_TP2_EP2 pid=44373) /usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_device.py:109: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
(Worker_TP2_EP2 pid=44373)   return func(*args, **kwargs)
(Worker_TP1_EP1 pid=44372) /usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_device.py:109: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
(Worker_TP1_EP1 pid=44372)   return func(*args, **kwargs)
(Worker_TP0_EP0 pid=44371) /usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_device.py:109: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
(Worker_TP0_EP0 pid=44371)   return func(*args, **kwargs)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:47 [expert_map_manager.py:245] [EP Rank 0/4] Expert parallelism is enabled. Expert placement strategy: linear. Local/global number of experts: 64/256. Experts local to global index map: 0->0, 1->1, 2->2, 3->3, 4->4, 5->5, 6->6, 7->7, 8->8, 9->9, 10->10, 11->11, 12->12, 13->13, 14->14, 15->15, 16->16, 17->17, 18->18, 19->19, 20->20, 21->21, 22->22, 23->23, 24->24, 25->25, 26->26, 27->27, 28->28, 29->29, 30->30, 31->31, 32->32, 33->33, 34->34, 35->35, 36->36, 37->37, 38->38, 39->39, 40->40, 41->41, 42->42, 43->43, 44->44, 45->45, 46->46, 47->47, 48->48, 49->49, 50->50, 51->51, 52->52, 53->53, 54->54, 55->55, 56->56, 57->57, 58->58, 59->59, 60->60, 61->61, 62->62, 63->63.
(Worker_TP3_EP3 pid=44374) /usr/local/python3.11.10/lib/python3.11/site-packages/torch/utils/_device.py:109: UserWarning: Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format. (Triggered internally at ../torch_npu/csrc/aten/common/TensorFactories.cpp:437.)
(Worker_TP3_EP3 pid=44374)   return func(*args, **kwargs)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:48 [weight_utils.py:857] Prefetching checkpoint files into page cache started (in background, num_threads=8, block_size=16777216 bytes)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:48 [weight_utils.py:895] Filesystem type for checkpoints: NFS. Checkpoint size: 89.44 GiB. Available RAM: 2195.92 GiB.
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:48 [weight_utils.py:857] Prefetching checkpoint files into page cache started (in background, num_threads=8, block_size=16777216 bytes)
Loading safetensors checkpoint shards:   0% Completed | 0/44 [00:00<?, ?it/s]
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:48 [weight_utils.py:857] Prefetching checkpoint files into page cache started (in background, num_threads=8, block_size=16777216 bytes)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944] WorkerProc failed to start.
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944] Traceback (most recent call last):
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 911, in worker_main
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     worker = WorkerProc(*args, **kwargs)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 680, in __init__
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.worker.load_model()
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 854, in load_model
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.model_runner.load_model()
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 305, in load_model
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 400, in load_model
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.model = model_loader.load_model(
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 75, in load_model
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.load_weights(model, model_config)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/default_loader.py", line 427, in load_weights
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     loaded_weights = model.load_weights(self.get_all_weights(model_config, model))
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1315, in load_weights
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return self._load_vq2a8_weights(weights)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1268, in _load_vq2a8_weights
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     if not scheme.load_expert_tensor(layer, expert_id, projection, field, value):
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py", line 118, in load_expert_tensor
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return self.weight_loader(getattr(layer, name), value, expert_id=expert_id, return_success=True)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py", line 198, in weight_loader
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     value = convert_expert_tensor(source_field, loaded_weight, spec, quant_type)
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_format.py", line 97, in convert_expert_tensor
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     raise ValueError("Grouped FFN out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.")
(Worker_TP2_EP2 pid=44373) ERROR 11-15 10:31:49 [multiproc_executor.py:944] ValueError: Grouped FFN out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.
(EngineCore pid=44333) INFO 11-15 10:31:49 [multiproc_executor.py:472] [shutdown] Executor: waiting for worker exit count=4
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944] WorkerProc failed to start.
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944] Traceback (most recent call last):
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 911, in worker_main
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     worker = WorkerProc(*args, **kwargs)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 680, in __init__
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.worker.load_model()
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 854, in load_model
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.model_runner.load_model()
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 305, in load_model
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 400, in load_model
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.model = model_loader.load_model(
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 75, in load_model
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.load_weights(model, model_config)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/default_loader.py", line 427, in load_weights
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     loaded_weights = model.load_weights(self.get_all_weights(model_config, model))
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1315, in load_weights
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return self._load_vq2a8_weights(weights)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1268, in _load_vq2a8_weights
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     if not scheme.load_expert_tensor(layer, expert_id, projection, field, value):
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py", line 118, in load_expert_tensor
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return self.weight_loader(getattr(layer, name), value, expert_id=expert_id, return_success=True)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py", line 198, in weight_loader
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     value = convert_expert_tensor(source_field, loaded_weight, spec, quant_type)
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_format.py", line 97, in convert_expert_tensor
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     raise ValueError("Grouped FFN out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.")
(Worker_TP0_EP0 pid=44371) ERROR 11-15 10:31:49 [multiproc_executor.py:944] ValueError: Grouped FFN out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.
Loading safetensors checkpoint shards:   0% Completed | 0/44 [00:00<?, ?it/s]
(Worker_TP0_EP0 pid=44371) 
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:49 [weight_utils.py:829] Prefetching checkpoint files: 10% (2/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:49 [weight_utils.py:857] Prefetching checkpoint files into page cache started (in background, num_threads=8, block_size=16777216 bytes)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:49 [weight_utils.py:829] Prefetching checkpoint files: 20% (3/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:49 [weight_utils.py:829] Prefetching checkpoint files: 30% (4/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:49 [weight_utils.py:829] Prefetching checkpoint files: 40% (5/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:49 [weight_utils.py:829] Prefetching checkpoint files: 10% (2/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:49 [weight_utils.py:829] Prefetching checkpoint files: 50% (6/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:49 [weight_utils.py:829] Prefetching checkpoint files: 60% (7/11)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944] WorkerProc failed to start.
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944] Traceback (most recent call last):
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 911, in worker_main
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     worker = WorkerProc(*args, **kwargs)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 680, in __init__
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.worker.load_model()
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 854, in load_model
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.model_runner.load_model()
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 305, in load_model
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 400, in load_model
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.model = model_loader.load_model(
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 75, in load_model
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     self.load_weights(model, model_config)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/default_loader.py", line 427, in load_weights
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     loaded_weights = model.load_weights(self.get_all_weights(model_config, model))
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1315, in load_weights
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return self._load_vq2a8_weights(weights)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1268, in _load_vq2a8_weights
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     if not scheme.load_expert_tensor(layer, expert_id, projection, field, value):
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py", line 118, in load_expert_tensor
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     return self.weight_loader(getattr(layer, name), value, expert_id=expert_id, return_success=True)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py", line 198, in weight_loader
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     value = convert_expert_tensor(source_field, loaded_weight, spec, quant_type)
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_format.py", line 97, in convert_expert_tensor
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944]     raise ValueError("Grouped FFN out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.")
(Worker_TP1_EP1 pid=44372) ERROR 11-15 10:31:49 [multiproc_executor.py:944] ValueError: Grouped FFN out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:49 [weight_utils.py:829] Prefetching checkpoint files: 20% (3/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 70% (8/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 30% (4/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 80% (9/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 40% (5/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 90% (10/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 50% (6/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 60% (7/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 70% (8/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 100% (11/11)
(Worker_TP2_EP2 pid=44373) INFO 11-15 10:31:50 [weight_utils.py:852] Prefetching checkpoint files into page cache finished in 1.67s
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 80% (9/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 10% (2/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 90% (10/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 20% (3/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 30% (4/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 40% (5/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 50% (6/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 60% (7/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 70% (8/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 80% (9/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 100% (11/11)
(Worker_TP0_EP0 pid=44371) INFO 11-15 10:31:50 [weight_utils.py:852] Prefetching checkpoint files into page cache finished in 1.81s
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 90% (10/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:829] Prefetching checkpoint files: 100% (11/11)
(Worker_TP1_EP1 pid=44372) INFO 11-15 10:31:50 [weight_utils.py:852] Prefetching checkpoint files into page cache finished in 1.78s
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944] WorkerProc failed to start.
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944] Traceback (most recent call last):
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 911, in worker_main
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     worker = WorkerProc(*args, **kwargs)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]              ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 680, in __init__
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     self.worker.load_model()
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/worker.py", line 854, in load_model
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     self.model_runner.load_model()
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/worker/v2/model_runner.py", line 305, in load_model
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     super().load_model(load_dummy_weights, *args, **kwargs)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/worker/gpu/model_runner.py", line 400, in load_model
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     self.model = model_loader.load_model(
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]                  ^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/base_loader.py", line 75, in load_model
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     self.load_weights(model, model_config)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     return func(*args, **kwargs)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/model_executor/model_loader/default_loader.py", line 427, in load_weights
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     loaded_weights = model.load_weights(self.get_all_weights(model_config, model))
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1315, in load_weights
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     return self._load_vq2a8_weights(weights)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/models/deepseek_v4/model.py", line 1268, in _load_vq2a8_weights
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     if not scheme.load_expert_tensor(layer, expert_id, projection, field, value):
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py", line 118, in load_expert_tensor
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     return self.weight_loader(getattr(layer, name), value, expert_id=expert_id, return_success=True)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32.py", line 198, in weight_loader
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     value = convert_expert_tensor(source_field, loaded_weight, spec, quant_type)
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/quantization/methods/w2a8/vq2a8_gs32_format.py", line 97, in convert_expert_tensor
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944]     raise ValueError("Grouped FFN out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.")
(Worker_TP3_EP3 pid=44374) ERROR 11-15 10:31:50 [multiproc_executor.py:944] ValueError: Grouped FFN out_dim_scale requires the low 13 FP32 bits to be zero; re-export the scale.
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 10% (2/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 20% (3/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 30% (4/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 40% (5/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 50% (6/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 60% (7/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 70% (8/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 80% (9/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 90% (10/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:829] Prefetching checkpoint files: 100% (11/11)
(Worker_TP3_EP3 pid=44374) INFO 11-15 10:31:51 [weight_utils.py:852] Prefetching checkpoint files into page cache finished in 1.70s
(EngineCore pid=44333) WARNING 11-15 10:31:54 [multiproc_executor.py:484] [shutdown] Executor: workers still running after grace period; sending SIGTERM count=3
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366] EngineCore failed to start.
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366] Traceback (most recent call last):
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1328, in run_engine_core
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     return func(*args, **kwargs)
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1085, in __init__
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     super().__init__(
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_profiling_chunk.py", line 198, in _patched_engine_core_init
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     original_init(self, *args, **kwargs)
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 134, in __init__
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     self.model_executor = executor_class(vllm_config)
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 116, in __init__
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     super().__init__(vllm_config)
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     return func(*args, **kwargs)
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/abstract.py", line 110, in __init__
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     self._init_executor()
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 214, in _init_executor
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     self.workers = WorkerProc.wait_for_ready(unready_workers)
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 808, in wait_for_ready
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366]     raise e from None
(EngineCore pid=44333) ERROR 11-15 10:31:54 [core.py:1366] Exception: WorkerProc initialization failed due to an exception in a background process. See stack trace for root cause.
(EngineCore pid=44333) Process EngineCore:
(EngineCore pid=44333) Traceback (most recent call last):
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/multiprocessing/process.py", line 314, in _bootstrap
(EngineCore pid=44333)     self.run()
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/multiprocessing/process.py", line 108, in run
(EngineCore pid=44333)     self._target(*self._args, **self._kwargs)
(EngineCore pid=44333)   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_engine_core.py", line 56, in _run_engine_core_patch_func
(EngineCore pid=44333)     return _OriginalRunEngineCore(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)
(EngineCore pid=44333)            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1370, in run_engine_core
(EngineCore pid=44333)     raise e
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1328, in run_engine_core
(EngineCore pid=44333)     engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)
(EngineCore pid=44333)                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=44333)     return func(*args, **kwargs)
(EngineCore pid=44333)            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 1085, in __init__
(EngineCore pid=44333)     super().__init__(
(EngineCore pid=44333)   File "/home/g00872988/vllm-ascend-vq2a8/vllm_ascend/patch/platform/patch_profiling_chunk.py", line 198, in _patched_engine_core_init
(EngineCore pid=44333)     original_init(self, *args, **kwargs)
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core.py", line 134, in __init__
(EngineCore pid=44333)     self.model_executor = executor_class(vllm_config)
(EngineCore pid=44333)                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 116, in __init__
(EngineCore pid=44333)     super().__init__(vllm_config)
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(EngineCore pid=44333)     return func(*args, **kwargs)
(EngineCore pid=44333)            ^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/abstract.py", line 110, in __init__
(EngineCore pid=44333)     self._init_executor()
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 214, in _init_executor
(EngineCore pid=44333)     self.workers = WorkerProc.wait_for_ready(unready_workers)
(EngineCore pid=44333)                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(EngineCore pid=44333)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/executor/multiproc_executor.py", line 808, in wait_for_ready
(EngineCore pid=44333)     raise e from None
(EngineCore pid=44333) Exception: WorkerProc initialization failed due to an exception in a background process. See stack trace for root cause.
(APIServer pid=43961) Traceback (most recent call last):
(APIServer pid=43961)   File "<frozen runpy>", line 198, in _run_module_as_main
(APIServer pid=43961)   File "<frozen runpy>", line 88, in _run_code
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/main.py", line 112, in <module>
(APIServer pid=43961)     main()
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/main.py", line 106, in main
(APIServer pid=43961)     args.dispatch_function(args)
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/cli/serve.py", line 154, in cmd
(APIServer pid=43961)     uvloop.run(run_server(args))
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/uvloop/__init__.py", line 92, in run
(APIServer pid=43961)     return runner.run(wrapper())
(APIServer pid=43961)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/asyncio/runners.py", line 118, in run
(APIServer pid=43961)     return self._loop.run_until_complete(task)
(APIServer pid=43961)            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=43961)   File "uvloop/loop.pyx", line 1515, in uvloop.loop.Loop.run_until_complete
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/uvloop/__init__.py", line 48, in wrapper
(APIServer pid=43961)     return await main
(APIServer pid=43961)            ^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 176, in run_server
(APIServer pid=43961)     await run_server_worker(listen_address, sock, args, **uvicorn_kwargs)
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 190, in run_server_worker
(APIServer pid=43961)     async with build_async_engine_client(
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 210, in __aenter__
(APIServer pid=43961)     return await anext(self.gen)
(APIServer pid=43961)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 58, in build_async_engine_client
(APIServer pid=43961)     async with build_async_engine_client_from_engine_args(
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 210, in __aenter__
(APIServer pid=43961)     return await anext(self.gen)
(APIServer pid=43961)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/entrypoints/launchers/api_server/entry.py", line 94, in build_async_engine_client_from_engine_args
(APIServer pid=43961)     async_llm = AsyncLLM.from_vllm_config(
(APIServer pid=43961)                 ^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/async_llm.py", line 235, in from_vllm_config
(APIServer pid=43961)     return cls(
(APIServer pid=43961)            ^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/async_llm.py", line 169, in __init__
(APIServer pid=43961)     self.engine_core = EngineCoreClient.make_async_mp_client(
(APIServer pid=43961)                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(APIServer pid=43961)     return func(*args, **kwargs)
(APIServer pid=43961)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 163, in make_async_mp_client
(APIServer pid=43961)     return AsyncMPClient(
(APIServer pid=43961)            ^^^^^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/tracing/otel.py", line 178, in sync_wrapper
(APIServer pid=43961)     return func(*args, **kwargs)
(APIServer pid=43961)            ^^^^^^^^^^^^^^^^^^^^^
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 1060, in __init__
(APIServer pid=43961)     super().__init__(
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/core_client.py", line 656, in __init__
(APIServer pid=43961)     with launch_core_engines(
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/contextlib.py", line 144, in __exit__
(APIServer pid=43961)     next(self.gen)
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/utils.py", line 1240, in launch_core_engines
(APIServer pid=43961)     wait_for_engine_startup(
(APIServer pid=43961)   File "/usr/local/python3.11.10/lib/python3.11/site-packages/vllm/v1/engine/utils.py", line 1320, in wait_for_engine_startup
(APIServer pid=43961)     raise RuntimeError(
(APIServer pid=43961) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
(APIServer pid=43961) [ERROR] 2026-11-15-10:31:59 (PID:43961, Device:-1, RankID:-1) ERR99999 UNKNOWN applicaiton exception
/usr/local/python3.11.10/lib/python3.11/multiprocessing/resource_tracker.py:254: UserWarning: resource_tracker: There appear to be 1 leaked shared_memory objects to clean up at shutdown
  warnings.warn('resource_tracker: There appear to be %d '
