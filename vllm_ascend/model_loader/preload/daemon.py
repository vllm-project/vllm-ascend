# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend adapter for the ``vllm.preload`` daemon."""

import gc
from collections.abc import Iterable

import torch
from vllm.config import set_current_vllm_config
from vllm.preload import daemon as upstream
from vllm.preload.transport import SeedConfig

from .npu_ipc import check_nd_tensors, resolve_npu_backend
from .utils import daemon_init_config, prepare_daemon_process


class AscendWeightCacheDaemon(upstream.WeightCacheDaemon):
    model: torch.nn.Module | None

    def __init__(
        self,
        *args,
        weight_cache_backend: str = "torch_ipc",
        seed_config: SeedConfig | None = None,
        warmup_cache_stores: Iterable[str] = (),
        **kwargs,
    ):
        backend = resolve_npu_backend(weight_cache_backend)
        if seed_config is not None and (seed_config.listen or seed_config.source or seed_config.seed_weights):
            raise ValueError("Daemon-to-daemon seeding is unsupported on Ascend")
        warmup_cache_stores = tuple(warmup_cache_stores)
        if warmup_cache_stores:
            raise ValueError("--warmup-cache-stores is unsupported on Ascend")
        super().__init__(
            *args,
            weight_cache_backend=backend,
            seed_config=seed_config,
            warmup_cache_stores=warmup_cache_stores,
            **kwargs,
        )

    def load_model(self) -> None:
        # Unlike engine workers, a preload process does not construct NPUWorker.
        prepare_daemon_process(self.vllm_config, self.device_index, self.model_config.seed)
        # Upstream initializes communication before entering its own model
        # config context. HCCL options need a config even when DP is 1.
        with set_current_vllm_config(daemon_init_config(self.vllm_config, self.distributed_init_method)):
            super().load_model()

    def warmup(self) -> None:
        # Upstream warmup caches FlashInfer and torch.compile artifacts. Ascend
        # engine workers own their kernel warmup and ACL graph capture.
        return

    def capture_state(self) -> None:
        from vllm_ascend.ops.rotary_embedding import clear_rope_caches

        if self.model is not None:
            check_nd_tensors(self.model)
        # Ascend keeps module-level RoPE tables beside upstream's _ROPE_DICT.
        # Model buffers are still reachable through self.model here.
        clear_rope_caches()
        super().capture_state()
        gc.collect()
        torch.npu.empty_cache()


def run_ascend_daemon(*args, **kwargs) -> None:
    """Importable spawn target; install device adapters in every new process."""
    from vllm.plugins import load_general_plugins

    from vllm_ascend import _ensure_global_patch
    from vllm_ascend.patch.platform.patch_preload import apply_preload_patch

    _ensure_global_patch()
    apply_preload_patch()
    # A spawn process does not inherit the engine's loader/model registries.
    # Initialize plugins only after device patches are fully installed.
    load_general_plugins()
    upstream._run_daemon_original(*args, **kwargs)
