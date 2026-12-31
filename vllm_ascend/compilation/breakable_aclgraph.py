#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import get_forward_context

import vllm_ascend.envs as ascend_envs
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.compilation.acl_graph import (
    get_draft_graph_params,
    get_draft_graph_prefill_params,
    get_graph_params,
    should_skip_empty_full_graph_replay_sync,
    weak_ref_workspaces,
)
from vllm_ascend.utils import use_updatable_graph


class BreakableACLGraphWrapper(BreakableCUDAGraphWrapper):
    _skip_empty_replay_sync: bool = False

    def __init__(
        self,
        runnable: Callable[..., Any],
        vllm_config: VllmConfig,
        use_eagle: bool = False,
        enable_enpu: bool = False,
    ) -> None:
        super().__init__(
            runnable=runnable,
            vllm_config=vllm_config,
        )

        self.use_eagle = use_eagle
        self.enable_enpu = enable_enpu
        self.attn_backend: Any = None
        self._skip_empty_replay_sync = ascend_envs.VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC
        if self._skip_empty_replay_sync:
            self.set_attn_backend = self._set_attn_backend

    def _set_attn_backend(self, attn_backend: Any) -> None:
        self.attn_backend = attn_backend

    def _capture(
        self,
        entry: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        forward_context = get_forward_context()
        is_full_capture = forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
        if is_full_capture:
            # Ascend FULL graph attention creates task groups and records the
            # mutable graph parameters only while this flag is set.
            forward_context.capturing = True

        output = super()._capture(entry, args, kwargs)

        if is_full_capture:
            # Keep the same workspace lifetime contract as ACLGraphWrapper.
            weak_ref_workspaces(get_graph_params())
            weak_ref_workspaces(get_draft_graph_params())
            weak_ref_workspaces(get_draft_graph_prefill_params())

        return output

    def _replay(
        self,
        entry: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        forward_context = get_forward_context()
        if forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
            # Match ACLGraphWrapper's ordering between async attention
            # parameter updates and the previous/current FULL graph replay.
            is_draft_model = bool(_EXTRA_CTX.is_draft_model)
            is_draft_eagle = is_draft_model and self.use_eagle
            if (
                not self.enable_enpu
                and not is_draft_eagle
                and not (
                    self._skip_empty_replay_sync
                    and should_skip_empty_full_graph_replay_sync(
                        num_tokens=forward_context.batch_descriptor.num_tokens,
                        is_draft_model=is_draft_model,
                        is_updatable_graph=use_updatable_graph(self.attn_backend),
                    )
                )
            ):
                torch.npu.current_stream().synchronize()
        return super()._replay(entry, args, kwargs)
