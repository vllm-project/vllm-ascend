# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

"""Kimi hybrid model state for the Ascend V2 runner."""

from typing import TYPE_CHECKING

from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


class AscendKimiModelState(AscendMambaHybridModelState):
    _skip_spec_cpu_length_sync = False

    def initialize_spec_cpu_length_sync(self, runner: "NPUModelRunner") -> None:
        """Check length consumers after draft attention and KV-cache groups have been bound."""
        self._skip_spec_cpu_length_sync = False
        self._skip_dcp_cpu_lengths = False
        spec = runner.speculative_config
        if (
            spec is None
            or runner.parallel_config.pipeline_parallel_size != 1
            or runner.parallel_config.prefill_context_parallel_size != 1
            or runner.ascend_config.sparse_kv_offload_config.enabled
            or spec.enable_adaptive_verification
        ):
            return

        uses_device_lengths = False
        architecture = runner.model_config.architecture
        if architecture == "KimiK31ForConditionalGeneration":
            if spec.method == "dflash":
                uses_device_lengths = self._dflash2_uses_device_lengths(runner)
            elif spec.method == "dspark":
                uses_device_lengths = self._gqa_dspark_uses_device_lengths(
                    runner
                ) or self._a3_dspark_uses_device_lengths(runner)
        elif (
            architecture in ("KimiK3ForConditionalGeneration", "KimiK3ForCausalLM")
            and spec.method == "dspark"
            and runner.parallel_config.decode_context_parallel_size > 1
            and runner.vllm_config.kv_transfer_config is None
        ):
            uses_device_lengths = self._a3_dspark_uses_device_lengths(runner)
            self._skip_dcp_cpu_lengths = uses_device_lengths
        if uses_device_lengths:
            # Drain a previous profiling copy before the runner stops waiting on its event.
            runner.num_computed_tokens_stream.synchronize()
            self._skip_spec_cpu_length_sync = True

    def _gqa_dspark_uses_device_lengths(self, runner: "NPUModelRunner") -> bool:
        draft = runner.speculator
        draft_config = runner.speculative_config.draft_model_config
        if (
            draft is None
            or draft_config is None
            or "Qwen3DSparkModel" not in (draft_config.architectures or ())
            or getattr(self, "device_metadata", None) is None
            or getattr(draft, "use_dcp", True)
        ):
            return False

        from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend

        backends = getattr(draft, "attn_backends", {})
        return bool(backends) and all(backend is AscendFlashAttentionBackend for backend in backends.values())

    @staticmethod
    def _target_uses_device_lengths(
        runner: "NPUModelRunner", draft_layer_names: set[str], *, require_matching_sfa: bool
    ) -> bool:
        from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadataBuilder
        from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder
        from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
        from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
        from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBuilder

        # SFA (including DCP), its indexer and KDA read exact lengths from the
        # device. Other builders may require the rejection-corrected host snapshot.
        supported = {
            AscendSFAMetadataBuilder,
            AscendSFADCPMetadataBuilder,
            AscendSFAIndexerMetadataBuilder,
            KimiKDAHostMetadataBuilder,
            AscendKimiKDARecoverSSMMetadataBuilder,
        }
        target_builders = {
            type(builder)
            for groups in runner.attn_groups
            for group in groups
            if any(name not in draft_layer_names for name in getattr(group, "layer_names", []) or [])
            for builder in getattr(group, "metadata_builders", []) or []
        }
        if not target_builders or not target_builders <= supported:
            return False
        if not require_matching_sfa:
            return True
        sfa_builders = target_builders & {AscendSFAMetadataBuilder, AscendSFADCPMetadataBuilder}
        expected_sfa_builder = (
            AscendSFADCPMetadataBuilder
            if runner.parallel_config.decode_context_parallel_size > 1
            else AscendSFAMetadataBuilder
        )
        return sfa_builders == {expected_sfa_builder}

    @classmethod
    def _dflash2_uses_device_lengths(cls, runner: "NPUModelRunner") -> bool:
        transfer = runner.vllm_config.kv_transfer_config
        if transfer is not None and (
            getattr(transfer, "kv_connector", None) != "MooncakeConnectorV2"
            or not getattr(transfer, "is_kv_consumer", False)
        ):
            # Only the Mooncake decode consumer has the same device-length
            # consumers as standalone decoding. Keep other PD topologies safe.
            return False

        from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
        from vllm_ascend.attention.mla_v1 import AscendMLABackend
        from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

        drafter = runner.speculator
        if not isinstance(drafter, AscendDFlash2Speculator):
            return False
        draft_layers = getattr(drafter, "attn_backends", {})
        # MLA prepares exact draft lengths itself; CANN FlashAttn consumes device lengths.
        if set(draft_layers.values()) not in ({AscendMLABackend}, {AscendFlashAttentionBackend}):
            return False
        return cls._target_uses_device_lengths(runner, set(draft_layers), require_matching_sfa=True)

    def _a3_dspark_uses_device_lengths(self, runner: "NPUModelRunner") -> bool:
        draft = runner.speculator
        draft_config = runner.speculative_config.draft_model_config
        if (
            not getattr(draft, "use_a3_mla_sink", False)
            or draft.attn_architecture != "MLA"
            or not draft.draft_attn_layer_names
            or draft_config is None
            or "K3DSparkModel" not in (draft_config.architectures or ())
        ):
            return False

        from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

        if self.recoverssm is not None and type(self.recoverssm) is not RecoverSSMState:
            return False
        # Native RecoverSSM also commits using device state indices after rejection.
        if runner.model_config.architecture == "KimiK31ForConditionalGeneration":
            return self._target_uses_device_lengths(runner, draft.draft_attn_layer_names, require_matching_sfa=False)
        return self._k3_dcp_uses_device_lengths(runner, draft.draft_attn_layer_names)

    @staticmethod
    def _k3_dcp_uses_device_lengths(runner: "NPUModelRunner", draft_layer_names: set[str]) -> bool:
        from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPMetadataBuilder
        from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
        from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBuilder

        # FIA and the A3 sink share a builder class. Check the actual selection
        # for every target group before dropping rejection-corrected host counts.
        found_mla = False
        for groups in runner.attn_groups:
            for group in groups:
                if not group.layer_names:
                    return False
                if all(name in draft_layer_names for name in group.layer_names):
                    continue
                if not group.metadata_builders:
                    return False
                for builder in group.metadata_builders:
                    if type(builder) in (KimiKDAHostMetadataBuilder, AscendKimiKDARecoverSSMMetadataBuilder):
                        continue
                    if type(builder) is not AscendMlaDCPMetadataBuilder:
                        return False
                    if not getattr(builder, "use_a3_mla_sink", False):
                        return False
                    if getattr(builder, "flashmla_state", None) is None:
                        return False
                    found_mla = True
        return found_mla

    def can_skip_spec_cpu_length_sync(self) -> bool:
        return self._skip_spec_cpu_length_sync
