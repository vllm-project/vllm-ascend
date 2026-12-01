# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Common scheduler-side logic for Mooncake KV transfer connectors."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import KVConnectorOutput

from vllm_ascend.ascend_config import (
    get_ascend_config,
    init_ascend_config,
    is_kimi_c8_config,
)
from vllm_ascend.core.kv_cache_interface import get_kv_cache_dcp_size, is_circular_kv_cache_spec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import uses_kimi_k31_paired_handoff

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


class MooncakeBaseConnectorScheduler:
    """Scheduler logic shared by Mooncake transfer modes."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        assert vllm_config.kv_transfer_config is not None

        self.vllm_config = vllm_config
        self._kimi_c8_enabled = is_kimi_c8_config(vllm_config)
        self._kimi_k31_paired_handoff = uses_kimi_k31_paired_handoff(vllm_config)
        self.kv_transfer_config = vllm_config.kv_transfer_config
        if self.kv_transfer_config.is_kv_consumer == self.kv_transfer_config.is_kv_producer:
            raise ValueError(
                f"Mooncake scheduler requires exactly one KV transfer role, got {self.kv_transfer_config.kv_role!r}"
            )
        self.kv_cache_config = kv_cache_config
        self.engine_id = engine_id
        self.block_size = vllm_config.cache_config.block_size
        self.num_speculative_tokens = (
            vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config is not None else 0
        )

        init_ascend_config(vllm_config)
        self.ascend_config = get_ascend_config()

        self.local_ip = get_ip()
        self.side_channel_host = self.local_ip
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.max_device_id = (
            self.tp_size
            * vllm_config.parallel_config.data_parallel_size
            * self.pcp_size
            * vllm_config.parallel_config.pipeline_parallel_size
        )

        # Worker handshake ports occupy
        # [kv_port, kv_port + dp_size * pp_size * pcp_size * tp_size).
        # Keep one scheduler control port per DP rank immediately after that
        # range so it cannot collide with a worker handshake socket.
        self.side_channel_port = (
            self.kv_transfer_config.kv_port + self.max_device_id + vllm_config.parallel_config.data_parallel_rank
        )

        self.kv_cache_groups = kv_cache_config.kv_cache_groups
        self.group_block_size = [group.kv_cache_spec.block_size for group in self.kv_cache_groups]
        self.group_unique_specs = [self._get_group_unique_specs(group) for group in self.kv_cache_groups]
        self.need_truncate = self._needs_prefill_token_truncation()

        logger.info("Initializing Mooncake Scheduler %s", engine_id)

    def _needs_prefill_token_truncation(self) -> bool:
        """Return whether Prefill must leave the last prompt token to Decode."""
        hf_config = getattr(self.vllm_config.model_config, "hf_config", None)
        compress_ratios = getattr(hf_config, "compress_ratios", None)
        uses_compressed_cache = isinstance(compress_ratios, (list, tuple, dict))
        has_state_group = any(
            isinstance(spec, MambaSpec) for group_specs in self.group_unique_specs for spec in group_specs
        )
        return uses_compressed_cache or has_state_group

    @staticmethod
    def _get_group_unique_specs(group: Any) -> list[Any]:
        if not isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs):
            return [group.kv_cache_spec]

        specs = []
        for layer_name in group.layer_names:
            layer_spec = group.kv_cache_spec.kv_cache_specs[layer_name]
            if layer_spec not in specs:
                specs.append(layer_spec)
        return specs

    def _get_transfer_block_ids(self, block_ids: BlockIds, prompt_len: int) -> BlockIds:
        """Return prompt blocks while retaining evicted-block padding.

        Attention groups are clipped by their block size. Circular groups keep
        their single state page. Mamba groups are not prompt-block aligned, so
        only their speculative tail blocks are removed.
        """
        if not block_ids:
            return block_ids

        assert len(block_ids) == len(self.group_unique_specs), "Number of KV cache groups must match"

        transfer_block_ids: list[list[int]] = []
        for blocks, block_size, group_specs in zip(
            block_ids,
            self.group_block_size,
            self.group_unique_specs,
        ):
            if all(is_circular_kv_cache_spec(spec) for spec in group_specs):
                # Circular caches own one request-lifetime ring block. It is
                # state, not a prompt-aligned attention-block sequence.
                transfer_block_ids.append(blocks)
            elif any(isinstance(spec, MambaSpec) for spec in group_specs):
                mamba_spec = next(spec for spec in group_specs if isinstance(spec, MambaSpec))
                if not (getattr(self, "_kimi_c8_enabled", False) or getattr(self, "_kimi_k31_paired_handoff", False)):
                    tail_blocks = mamba_spec.num_speculative_blocks
                    transfer_block_ids.append(blocks[:-tail_blocks] if tail_blocks else blocks)
                    continue
                if mamba_spec.mamba_cache_mode == "align":
                    # Aligned Mamba state is position-indexed and prefix-cacheable.
                    # Publish exactly the state block containing the last P token;
                    # the receiver must not infer it from the global draft-token
                    # count or from the tail of an unhashed suffix.
                    state_blocks = cdiv(prompt_len, block_size)
                    if state_blocks <= 0 or state_blocks > len(blocks):
                        raise RuntimeError(
                            "Invalid aligned Mamba state block metadata: "
                            f"prompt_len={prompt_len}, block_size={block_size}, "
                            f"required_block_count={state_blocks}, available_block_count={len(blocks)}"
                        )
                    state_block = blocks[state_blocks - 1]
                    if getattr(self, "_kimi_k31_paired_handoff", False) and state_block <= 0:
                        raise RuntimeError(f"Mooncake Kimi K3.1 checkpoint is missing at prompt length {prompt_len}")
                    transfer_block_ids.append([state_block])
                elif mamba_spec.num_speculative_blocks > 0:
                    transfer_block_ids.append(blocks[: -mamba_spec.num_speculative_blocks])
                else:
                    transfer_block_ids.append(blocks)
            else:
                # SWA and GQA draft caches retain TP-local block geometry.
                cp_size = max(
                    (
                        1 if isinstance(spec, SlidingWindowSpec) else get_kv_cache_dcp_size(spec, self.dcp_size)
                        for spec in group_specs
                    ),
                    default=1,
                )
                num_prompt_blocks = cdiv(prompt_len, block_size * cp_size)
                transfer_block_ids.append(blocks[:num_prompt_blocks])
        return tuple(transfer_block_ids)

    def _state_prefill_token_count(self, num_prompt_tokens: int) -> int:
        """Return the prompt token count transferred for stateful models."""
        if self.need_truncate and (num_prompt_tokens > 1 or getattr(self, "_kimi_k31_paired_handoff", False)):
            return max(0, num_prompt_tokens - 1)
        return num_prompt_tokens

    def _truncate_request_for_prefill(self, request: "Request") -> None:
        """Drop the last P-side prompt token for stateful model transfer."""
        params = request.kv_transfer_params
        if (
            params is None
            or not self.need_truncate
            or params.get("_p_side_truncated")
            or request.num_prompt_tokens <= 1
        ):
            return

        if request.prompt_token_ids is not None:
            request.prompt_token_ids.pop()
        elif request.prompt_embeds is not None:
            request.prompt_embeds = request.prompt_embeds[:-1]
        else:
            return

        request._all_token_ids.pop()
        request.num_prompt_tokens -= 1
        request.max_tokens = 1
        params["_p_side_truncated"] = True

    def on_new_request(self, request: "Request") -> None:
        # Truncate before local prefix-cache lookup so its hit count stays
        # consistent with the prompt length used by the scheduler.
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode") and self.need_truncate:
            self._truncate_request_for_prefill(request)

    def shutdown(self) -> None:
        """Release scheduler-side resources when the engine shuts down."""
        raise NotImplementedError

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        raise NotImplementedError

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int | None, bool]:
        raise NotImplementedError

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        raise NotImplementedError

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        raise NotImplementedError

    def request_finished(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        raise NotImplementedError

    def set_xfer_handshake_metadata_from_workers(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        """Set worker transfer metadata on a concrete scheduler."""
        raise NotImplementedError

    def set_xfer_handshake_metadata(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        """Handle the legacy port-offset-keyed handshake entry point."""
        self.set_xfer_handshake_metadata_from_workers(metadata)


__all__ = ["MooncakeBaseConnectorScheduler"]
