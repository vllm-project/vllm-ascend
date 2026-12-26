# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Device-only adapters around upstream's ``vllm.preload`` IPC weight cache."""

import sys

from vllm_ascend.model_loader.preload import preload_supported

_CLI_MODULE = "vllm.entrypoints.cli.preload"


def apply_preload_patch() -> None:
    if not preload_supported():
        return
    # Lazy imports avoid the loader/platform import cycle during discovery.
    from vllm.preload import daemon, protocol
    from vllm.preload.ipc_backends import IPC_BACKENDS

    from vllm_ascend.model_loader.preload.daemon import AscendWeightCacheDaemon, run_ascend_daemon
    from vllm_ascend.model_loader.preload.npu_ipc import NPU_IPC_BACKEND, NPUIPCBackend

    if hasattr(daemon, "_run_daemon_original"):
        return
    # The loader accepts any backend name present here, and the CLI resolves
    # --weight-cache-backend choices against the same dict at parse time.
    IPC_BACKENDS[NPU_IPC_BACKEND] = NPUIPCBackend
    daemon._run_daemon_original = daemon._run_daemon
    protocol._check_ipc_platform_support_original = protocol.check_ipc_platform_support
    daemon._run_daemon = run_ascend_daemon
    daemon.WeightCacheDaemon = AscendWeightCacheDaemon
    # check_weight_cache_loader_support resolves this name in protocol.
    protocol.check_ipc_platform_support = check_ipc_platform_support
    cli = sys.modules.get(_CLI_MODULE)
    if cli is not None:
        cli.__dict__["check_ipc_platform_support"] = check_ipc_platform_support


def check_ipc_platform_support() -> None:
    from vllm.platforms import current_platform
    from vllm.preload import protocol

    if current_platform.device_type == "npu":
        return
    protocol._check_ipc_platform_support_original()


apply_preload_patch()
