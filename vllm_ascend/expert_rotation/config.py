#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Configuration for the static/rotating expert split (prefill-oriented offload).

Each MoE layer's local experts are divided into:
  - static experts   (first ``E - R`` local experts, resident in HBM for all layers)
  - rotating experts (last ``R`` local experts, stored in pinned host memory only;
    two shared HBM slots rotate layer blocks L / L+1 while the compute stream
    works on layer L)

The rotating count ``R`` is the knob that trades HBM capacity against H2D
bandwidth: it is intentionally NOT chosen by expert hotness (during prefill
nearly every expert is hit) and NOT fixed to half of the local experts.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, StrictInt, model_validator

from vllm_ascend.config_utils import config


@config(config=ConfigDict(frozen=True))
class ExpertRotationConfig:
    """Prefill-only split between a static prefix and a host-resident suffix."""

    enabled: bool = False
    num_rotating_experts: int = 0
    fallback_mode: Literal["sync_load", "error"] = "sync_load"
    prefetch_enabled: bool = False
    num_slots: Literal[2, 4] = 2
    verify_split: bool = False
    pre_sized: bool = False
    host_numa_nodes: tuple[StrictInt, ...] | None = None
    host_allocator: Literal["torch", "va0", "memfabric"] = "torch"
    memfabric_pool_size_gb: float | None = None
    wrap_prefetch: bool = False
    merged_gmm: bool = True
    list_layout: bool = False

    @model_validator(mode="after")
    def _validate_capacity(self):
        if self.enabled and self.num_rotating_experts <= 0:
            raise ValueError("expert_rotation_config.num_rotating_experts must be positive when enabled")
        return self

    def as_offload_config(self, local_count: int):
        from vllm_ascend.ascend_config import ExpertOffloadConfig

        allocator: Literal["torch", "va0", "memfabric", "linux_hugetlb_2m"] = self.host_allocator
        if self.host_numa_nodes is not None:
            if allocator != "va0":
                raise ValueError("explicit HugeTLB placement requires the legacy ACL copy path")
            allocator = "linux_hugetlb_2m"
        if self.num_rotating_experts >= local_count:
            raise ValueError("num_rotating_experts must be smaller than the local expert count")
        return ExpertOffloadConfig(
            enabled=True,
            residency_policy="static",
            num_device_experts=local_count - self.num_rotating_experts,
            host_allocator=allocator,
            host_numa_nodes=self.host_numa_nodes,
            transfer_backend="memfabric" if allocator == "memfabric" else "acl",
            memfabric_pool_size_gb=self.memfabric_pool_size_gb,
            num_layer_buffers=self.num_slots,
            prefetch_enabled=self.prefetch_enabled,
            wrap_prefetch=self.wrap_prefetch,
            merged_gmm=self.merged_gmm,
            list_layout=self.list_layout,
            verify_split=self.verify_split,
        )

    def validate_against_vllm_config(self, vllm_config, *, fused_mc2: int, megamoe_supported: bool) -> None:
        if not self.enabled:
            return
        self.validate_static_execution(vllm_config, fused_mc2=fused_mc2, megamoe_supported=megamoe_supported)

    @staticmethod
    def validate_static_execution(vllm_config, *, fused_mc2: int, megamoe_supported: bool) -> None:
        if vllm_config.parallel_config.enable_eplb:
            raise ValueError("expert_rotation_config requires fixed expert placement, disable EPLB")
        if getattr(vllm_config.parallel_config, "enable_dbo", False):
            raise ValueError("overlapping forwards cannot share static expert buffers")
        # The factory normalizes CANN MegaMoE (2) and dispatch_ffn_combine (1)
        # to the same integer. Check the original request before accepting K31.
        if fused_mc2 and not (
            vllm_config.load_config.load_format == "k31_full_stream"
            and (vllm_config.additional_config or {}).get("enable_fused_mc2") == 2
            and fused_mc2 == 1
            and megamoe_supported
        ):
            raise ValueError("expert rotation requires unfused MC2 or K31 CANN MegaMoE (enable_fused_mc2=2)")
        if vllm_config.lora_config is not None:
            raise ValueError("MoE LoRA is incompatible with expert rotation")
        if not getattr(getattr(vllm_config, "model_config", None), "enforce_eager", True):
            raise ValueError("static expert offload requires --enforce-eager")
        mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
        if mode is not None and mode.name != "NONE":
            raise ValueError("expert rotation requires eager execution (--enforce-eager)")
