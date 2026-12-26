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
        architecture = runner.model_config.architecture
        k3_pipeline = (
            architecture == "KimiK3ForConditionalGeneration" and runner.parallel_config.pipeline_parallel_size > 1
        )
        if k3_pipeline and spec is not None:
            # Reinitialization may switch a stage back to a host length consumer.
            runner.sync_spec_pp_cpu_counts = True
        if spec is None or runner.ascend_config.sparse_kv_offload_config.enabled or spec.enable_adaptive_verification:
            return

        uses_device_lengths = False
        if architecture == "KimiK31ForConditionalGeneration":
            if (
                runner.parallel_config.pipeline_parallel_size != 1
                or runner.parallel_config.prefill_context_parallel_size != 1
            ):
                return
            if spec.method == "dflash":
                uses_device_lengths = self._dflash2_uses_device_lengths(runner)
            elif spec.method == "dspark":
                uses_device_lengths = self._gqa_dspark_uses_device_lengths(
                    runner
                ) or self._a3_dspark_uses_device_lengths(runner)
        elif (
            architecture == "KimiK3ForConditionalGeneration"
            and spec.method == "dspark"
            and runner.parallel_config.decode_context_parallel_size > 1
            and runner.vllm_config.kv_transfer_config is None
        ):
            uses_device_lengths = self._a3_dspark_uses_device_lengths(runner)
            if uses_device_lengths:
                # The hybrid policy also verified every target MLA group.
                runner.use_fia = False
                if k3_pipeline:
                    runner.sync_spec_pp_cpu_counts = False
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
        from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPMetadataBuilder
        from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadataBuilder
        from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder
        from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
        from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
        from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBuilder

        is_k3 = runner.model_config.architecture == "KimiK3ForConditionalGeneration"
        target_builders: list[object] = []
        for groups in runner.attn_groups:
            for group in groups:
                names = getattr(group, "layer_names", None) or []
                if names and all(name in draft_layer_names for name in names):
                    continue
                builders = getattr(group, "metadata_builders", None) or []
                if is_k3 and (not names or not builders):
                    return False
                if names:
                    target_builders.extend(builders)

        kda = {KimiKDAHostMetadataBuilder, AscendKimiKDARecoverSSMMetadataBuilder}
        if is_k3:
            # Check every instance: different groups can select different backends.
            mla = [builder for builder in target_builders if type(builder) not in kda]
            return bool(mla) and all(
                type(builder) is AscendMlaDCPMetadataBuilder and builder.supports_device_lengths for builder in mla
            )

        supported = kda | {AscendSFAMetadataBuilder, AscendSFADCPMetadataBuilder, AscendSFAIndexerMetadataBuilder}
        target_types = {type(builder) for builder in target_builders}
        if not target_types or not target_types <= supported:
            return False
        if not require_matching_sfa:
            return True
        sfa_builders = target_types & {AscendSFAMetadataBuilder, AscendSFADCPMetadataBuilder}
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
        if draft_config is None or "K3DSparkModel" not in (draft_config.architectures or ()):
            return False
        if draft is None:
            # Only the last PP rank owns the speculator.
            if runner.parallel_config.pipeline_parallel_size == 1 or getattr(runner, "is_last_pp_rank", True):
                return False
            draft_layers: set[str] = set()
        else:
            if not (
                getattr(draft, "use_a3_mla_sink", False)
                and draft.attn_architecture == "MLA"
                and draft.draft_attn_layer_names
            ):
                return False
            draft_layers = draft.draft_attn_layer_names

        from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

        if self.recoverssm is not None and type(self.recoverssm) is not RecoverSSMState:
            return False
        # Native RecoverSSM also commits using device state indices after rejection.
        return self._target_uses_device_lengths(runner, draft_layers, require_matching_sfa=False)

    def can_skip_spec_cpu_length_sync(self) -> bool:
        return self._skip_spec_cpu_length_sync
