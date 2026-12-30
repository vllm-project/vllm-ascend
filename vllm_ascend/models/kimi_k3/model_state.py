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
        if runner.model_config.architecture == "KimiK3ForConditionalGeneration":
            uses_device_lengths = spec.method == "dspark" and self._a3_dspark_uses_device_lengths(runner)
        elif runner.model_config.architecture != "KimiK31ForConditionalGeneration":
            return
        elif spec.method == "dflash":
            uses_device_lengths = self._dflash2_uses_device_lengths(runner)
        elif spec.method == "dspark":
            uses_device_lengths = self._gqa_dspark_uses_device_lengths(runner) or self._a3_dspark_uses_device_lengths(
                runner
            )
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

        kda = {KimiKDAHostMetadataBuilder, AscendKimiKDARecoverSSMMetadataBuilder}
        target_builders = {
            type(builder)
            for groups in runner.attn_groups
            for group in groups
            if any(name not in draft_layer_names for name in getattr(group, "layer_names", []) or [])
            for builder in getattr(group, "metadata_builders", []) or []
        }
        if runner.model_config.architecture == "KimiK3ForConditionalGeneration":
            from vllm_ascend.attention.flash_attention_v3_mla import (
                AscendFlashAttnV3MLADCPMetadataBuilder,
                AscendFlashAttnV3MLAMetadataBuilder,
            )

            # FA3 reads rejection-corrected lengths on device. In a mixed batch
            # FIA prefill reads only prefill rows, which have no draft rejection.
            mla = (
                AscendFlashAttnV3MLADCPMetadataBuilder
                if runner.parallel_config.decode_context_parallel_size > 1
                else AscendFlashAttnV3MLAMetadataBuilder
            )
            return mla in target_builders and target_builders <= {mla, *kda}

        # K3.1 SFA, its indexer and KDA also read corrected device lengths.
        supported = {AscendSFAMetadataBuilder, AscendSFADCPMetadataBuilder, AscendSFAIndexerMetadataBuilder, *kda}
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
        from vllm_ascend.attention.flash_attention_v3_mla import AscendFlashAttnV3MLABackend
        from vllm_ascend.attention.flashmla import AscendFlashMLABackend
        from vllm_ascend.attention.mla_v1 import AscendMLABackend
        from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator

        drafter = runner.speculator
        if not isinstance(drafter, AscendDFlash2Speculator):
            return False
        draft_layers = getattr(drafter, "attn_backends", {})
        # MLA prepares exact draft lengths itself; CANN FlashAttn consumes device lengths.
        draft_backends = set(draft_layers.values())
        # A windowed MLA draft can pair FlashMLA layers with full-attention FIA layers.
        if not draft_backends or (
            draft_backends != {AscendFlashAttentionBackend}
            and not draft_backends <= {AscendMLABackend, AscendFlashAttnV3MLABackend, AscendFlashMLABackend}
        ):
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
        return self._target_uses_device_lengths(runner, draft.draft_attn_layer_names, require_matching_sfa=False)

    def can_skip_spec_cpu_length_sync(self) -> bool:
        return self._skip_spec_cpu_length_sync
