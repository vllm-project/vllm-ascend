# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit --worker-cls for diagnosing VQ2A8 MRV2 native crashes."""

import torch

from vllm_ascend.worker.v2.diagnostics import WorkerDiagnostics, validate_options
from vllm_ascend.worker.worker import NPUWorker


class DiagnosticNPUWorker(NPUWorker):
    def init_device(self):
        options = validate_options(self.vllm_config.additional_config["vq2a8_diagnostics"])
        if not getattr(self, "use_v2_model_runner", True) or self.vllm_config.speculative_config is not None:
            raise ValueError("VQ2A8 diagnostics require MRV2 without speculative decoding")
        parallel = self.parallel_config
        if any(
            size != 1
            for size in (
                parallel.data_parallel_size,
                parallel.pipeline_parallel_size,
                parallel.prefill_context_parallel_size,
                parallel.decode_context_parallel_size,
            )
        ):
            raise ValueError("VQ2A8 diagnostics currently require DP=PP=PCP=DCP=1")
        self.diagnostics = WorkerDiagnostics(
            options["directory"],
            self.rank,
            synchronize=options["synchronize"],
            gather_backend=options.get("gather_backend", "triton"),
            sync=torch.npu.synchronize,
            memory=self._diagnostic_memory,
        )
        self.diagnostics.enable_faults()
        self.diagnostics.snapshot_runtime("init")
        super().init_device()
        self.diagnostics.enable_faults()

    def _diagnostic_memory(self):
        return {
            "allocated": torch.npu.memory_allocated(self.device),
            "reserved": torch.npu.memory_reserved(self.device),
            "peak_allocated": torch.npu.max_memory_allocated(self.device),
        }

    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        self.diagnostics.install(self.model_runner)

    def execute_model(self, scheduler_output):
        if self.diagnostics.step == 0:
            self.diagnostics.enable_faults()
            self.diagnostics.snapshot_runtime("before_requests")
            manager = self.model_runner.cudagraph_manager
            if manager is not None:
                self.diagnostics.wrap(manager, "run_fullgraph", "decode_graph")
        try:
            with self.diagnostics.execution(scheduler_output):
                return super().execute_model(scheduler_output)
        except BaseException:
            self.diagnostics.snapshot_runtime("exception")
            raise

    def sample_tokens(self, grammar_output):
        # MRV2 sampling is a separate RPC, after execute_model has returned.
        self.diagnostics.active = True
        try:
            with self.diagnostics.phase("sample_tokens"):
                return super().sample_tokens(grammar_output)
        finally:
            self.diagnostics.active = False
