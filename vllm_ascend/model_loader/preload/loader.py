# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend adapter for ``IpcWeightCacheLoader``."""

import gc
import socket

import psutil
import torch
from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.model_loader.ipc_weight_cache_loader import IpcWeightCacheLoader
from vllm.preload.protocol import WeightCacheState

from .config import mark_daemon_owned_weights, validate_preload_config
from .utils import model_construction_state, peer_process


class AscendIpcWeightCacheLoader(IpcWeightCacheLoader):
    """Keep upstream transport/lifecycle and specialize NPU model binding.

    Upstream removed the copy mode; weights are always shared zero-copy, with
    an optional disk fallback. Daemon loss follows upstream's warn-and-continue
    policy. CANN releases shared physical memory only after all handle owners
    release it, so a replacement daemon may allocate a second copy.
    """

    preload_daemon_process: psutil.Process | None = None
    _capture_daemon_process = False
    _imported_daemon_weights = False

    def _connect(self, timeout: float) -> socket.socket:
        conn = super()._connect(timeout)
        if self._capture_daemon_process:
            # Identify the process on the same connection that supplies the
            # startup charge. A later connection can reach a replacement.
            self.preload_daemon_process = peer_process(conn)
        return conn

    def get_external_weight_memory(self, vllm_config: VllmConfig) -> int:
        validate_preload_config(vllm_config)
        self.preload_daemon_process = None
        self._capture_daemon_process = self.fallback
        try:
            return super().get_external_weight_memory(vllm_config)
        finally:
            self._capture_daemon_process = False

    def load_model(self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = "") -> torch.nn.Module:
        validate_preload_config(vllm_config)
        self._imported_daemon_weights = False
        model = super().load_model(vllm_config, model_config, prefix)
        if self._imported_daemon_weights:
            mark_daemon_owned_weights(model)
        return model

    def _fallback_load(self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str) -> torch.nn.Module:
        # Upstream clears partially rebuilt records before calling us from
        # its exception handler. Reclaim unused memory before disk allocation.
        gc.collect()
        torch.accelerator.empty_cache()
        return super()._fallback_load(vllm_config, model_config, prefix)

    def _build_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str, state: WeightCacheState
    ) -> torch.nn.Module:
        from vllm_ascend.ops.rotary_embedding import rebind_rope_caches

        with model_construction_state(vllm_config):
            model = super()._build_model(vllm_config, model_config, prefix, state)
            rebind_rope_caches(model)
        self._imported_daemon_weights = True
        return model
