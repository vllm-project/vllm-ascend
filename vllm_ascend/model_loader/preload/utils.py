# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend preload helpers shared by the loader and daemon adapters."""

import socket
import struct
import sys
from contextlib import contextmanager
from copy import copy
from urllib.parse import urlsplit

import psutil
import torch
from torch.utils.hooks import RemovableHandle
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.utils.torch_utils import set_random_seed

from .config import validate_preload_config


@contextmanager
def model_construction_state(vllm_config: VllmConfig):
    """Roll back constructor registries when upstream falls back to disk."""
    from vllm_ascend.ops.rotary_embedding import rope_cache_construction

    context = vllm_config.compilation_config.static_forward_context
    previous_context = dict(context)
    dynamo = sys.modules.get("torch._dynamo.convert_frame")
    previous_hooks = frozenset(getattr(dynamo, "_bytecode_hooks", {}))
    with rope_cache_construction():
        try:
            yield
        except BaseException:
            # A compiled model can register a bound callback during construction.
            # Detach only callbacks created by this failed attempt, otherwise the
            # discarded meta model stays alive across the normal disk fallback.
            dynamo = sys.modules.get("torch._dynamo.convert_frame")
            hooks = getattr(dynamo, "_bytecode_hooks", {})
            for hook_id, callback in list(hooks.items()):
                if hook_id in previous_hooks:
                    continue
                owner = getattr(callback, "__self__", None)
                handle = getattr(owner, "_bytecode_hook_handle", None)
                if (
                    isinstance(owner, torch.nn.Module)
                    and isinstance(handle, RemovableHandle)
                    and handle.id == hook_id
                    and handle.hooks_dict_ref() is hooks
                ):
                    handle.remove()
            context.clear()
            context.update(previous_context)
            raise


def peer_process(conn: socket.socket) -> psutil.Process | None:
    """The process on the other end of a Unix socket, when the OS reports it."""
    if not hasattr(socket, "SO_PEERCRED"):
        return None
    try:
        credentials = struct.Struct("3i")
        pid, _, _ = credentials.unpack(conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, credentials.size))
        return psutil.Process(pid) if pid > 0 else None
    except (OSError, psutil.Error):
        return None


def prepare_daemon_process(vllm_config: VllmConfig, device_index: int, seed: int | None) -> None:
    """Install the NPU runtime state that NPUWorker sets up in engine workers."""
    from vllm_ascend import ops
    from vllm_ascend.utils import adapt_patch, register_ascend_customop, register_ascend_fla_customop

    validate_preload_config(vllm_config)
    torch.npu.set_device(device_index)
    torch.npu.config.allow_internal_format = True
    adapt_patch()
    with set_current_vllm_config(vllm_config):
        ops.register_dummy_fusion_op()
        register_ascend_customop(vllm_config)
        register_ascend_fla_customop()
        set_random_seed(seed)


def daemon_init_config(vllm_config: VllmConfig, distributed_init_method: str) -> VllmConfig:
    """Config to hold while the daemon initializes HCCL, even when DP is 1."""
    if vllm_config.parallel_config.nnodes <= 1:
        return vllm_config
    rendezvous = urlsplit(distributed_init_method)
    if rendezvous.scheme != "tcp" or rendezvous.hostname is None or rendezvous.port is None:
        raise ValueError("Multi-node Ascend preload requires a TCP rendezvous with an explicit port")
    # Upstream uses the config's master endpoint for multi-node TP.
    # Keep the daemon's endpoint without changing the engine config.
    init_config = copy(vllm_config)
    init_config.parallel_config = copy(vllm_config.parallel_config)
    init_config.parallel_config.master_addr = rendezvous.hostname
    init_config.parallel_config.master_port = rendezvous.port
    return init_config
