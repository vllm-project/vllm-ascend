# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-build MXFP8 plan sharing and decode metadata reuse."""

from copy import copy
from dataclasses import replace

from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackend, AscendC8MXFPMetadataBuilder
from vllm_ascend.attention.attention_v1 import AscendMetadata


class QFAVerifyStep:
    """Share only request-level data. Writable tables and slot indices stay local."""

    @classmethod
    def create(cls, groups, tables, offsets, lengths, *, reuse, full_graph):
        targets = {
            id(group)
            for row in groups
            for group in row
            if getattr(group, "backend", None) is AscendC8MXFPAttentionBackend
            and type(group.get_metadata_builder(0)) is AscendC8MXFPMetadataBuilder
        }
        if len(targets) < 2:
            return None
        reuse = reuse and lengths.device.type == "npu"
        mapped = {}
        if reuse and full_graph:
            from vllm_ascend.worker.v2.batched_tables import map_target_tables

            mapped = map_target_tables(groups, tables, targets)
        return cls(targets, offsets, lengths, reuse, mapped)

    def __init__(self, targets, offsets, lengths, reuse, mapped):
        self.targets = targets
        self.offsets = offsets
        self.lengths = lengths
        self.reuse = reuse
        self.mapped = mapped
        self.plans = {}
        self.templates = {}

    def attach(self, group, metadata):
        if (
            id(group) in self.targets
            and isinstance(metadata, AscendMetadata)
            and metadata.query_start_loc_gpu is self.offsets
            and metadata.seq_lens_gpu is self.lengths
        ):
            metadata.qfa_metadata_cache["verify_plans"] = self.plans

    def can_reuse(self, group, common, extra):
        return (
            self.reuse
            and id(group) in self.targets
            and not extra
            and common.query_start_loc is self.offsets
            and common.seq_lens is self.lengths
            and common.block_table_tensor is not None
        )

    def build(self, group, builder, common):
        table = common.block_table_tensor
        mapped = self.mapped.get(id(group))
        spec = builder.speculative_config
        key = None
        if builder.metadata_cls is AscendMetadata and spec is not None and spec.speculator_config.parallel_drafting:
            key = (
                id(builder.vllm_config),
                getattr(builder, "device_only_qfa_lengths", False),
                builder.decode_threshold,
                common.causal,
                id(common.is_prefilling),
            )
        template = self.templates.get(key)
        if template is None:
            if mapped is None:
                metadata = group.build_metadata(common_prefix_len=0, common_attn_metadata=common)
            else:
                metadata = builder.build(0, replace(common, block_table_tensor=mapped))
            if (
                key is not None
                and metadata.num_prefills == 0
                and metadata.seq_lens is self.lengths
                and metadata.block_tables.shape[0] == table.shape[0]
            ):
                self.templates[key] = metadata
            return metadata

        metadata = copy(template)
        metadata.block_tables = mapped if mapped is not None else group.map_to_kernel_block_table(table)
        metadata.slot_mapping = common.slot_mapping[: common.num_actual_tokens]
        if template.seq_lens_list is not None:
            metadata.seq_lens_list = template.seq_lens_list.copy()
        metadata.actual_seq_lengths_q = template.actual_seq_lengths_q.copy()
        metadata.qfa_metadata_cache = {}
        metadata.qfa_int8_step_cache = {}
        return metadata
