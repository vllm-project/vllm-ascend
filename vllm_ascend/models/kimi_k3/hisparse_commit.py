# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Batch the post-sampling commit only. Forward metadata and cache ownership stay per group."""

from dataclasses import dataclass, replace

import torch

from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext


@dataclass
class _LayerCommit:
    context: KDARecoverSSMCommitContext
    pages: tuple[torch.Tensor, ...]
    scratch: torch.Tensor

    def commit(self, num_accepted_tokens, state_indices, query_start_loc, **kwargs):
        # Materialize at commit time, after replay and on the consumer stream.
        batch = state_indices.shape[0]
        indices = self.scratch[:batch]
        torch.stack([page[:batch, 0] for page in self.pages], dim=1, out=indices)
        self.context.commit(num_accepted_tokens, indices, query_start_loc, **kwargs)


class HiSparseKDACommitBatcher:
    """Share a commit across compatible KDA groups in one pure speculative batch."""

    def __init__(self, forward_context):
        self.forward_context = forward_context
        self._contexts = ()
        self._names = ()
        self._combined = None
        self._scratch = None

    def prepare(self, metadata, attn_groups):
        names = []
        contexts = []
        pages = []
        batch = None
        for groups in attn_groups:
            for group in groups:
                name = group.layer_names[0]
                item = metadata[name]
                context = getattr(item, "recoverssm_context", None)
                if not isinstance(context, KDARecoverSSMCommitContext):
                    continue
                commit = item.recoverssm_commit
                if (
                    commit is None
                    or commit.align is not None
                    or commit.request_indices is not None
                    or item.num_prefills
                    or item.num_decodes
                    or not item.num_spec_decodes
                    or (batch is not None and batch != item.num_spec_decodes)
                    or len(context.checkpoints) != len(group.layer_names)
                    or getattr(item, "pcp_context", None) is not None
                ):
                    return metadata
                batch = item.num_spec_decodes
                page = commit.state_indices
                if (
                    page.ndim != 2
                    or page.shape[0] < batch
                    or not page.shape[1]
                    or page.dtype not in (torch.int32, torch.int64)
                    or page.device != context.checkpoints[0].device
                ):
                    return metadata
                if pages and (page.dtype != pages[0].dtype or page.device != pages[0].device):
                    return metadata
                names.extend(group.layer_names)
                contexts.append(context)
                pages.extend([page] * len(group.layer_names))

        if len(contexts) < 2 or len(set(names)) != len(names):
            return metadata

        # The metadata builder replaces its context when storage is rebound.
        if (
            tuple(names) != self._names
            or len(contexts) != len(self._contexts)
            or any(a is not b for a, b in zip(contexts, self._contexts))
        ):
            self._bind(names, contexts, pages[0])
        if (
            self._combined is None
            or batch > self._scratch.shape[0]
            or pages[0].dtype != self._scratch.dtype
            or pages[0].device != self._scratch.device
        ):
            return metadata
        # RecoverSSMState records only RecoverSSMMetadata values. Suppress the
        # followers in a private view so they cannot apply the same update twice.
        view = metadata.copy()
        view.update(dict.fromkeys(names[1:]))
        view[names[0]] = replace(
            metadata[names[0]], recoverssm_context=_LayerCommit(self._combined, tuple(pages), self._scratch)
        )
        return view

    def _bind(self, names, contexts, page):
        self._names = tuple(names)
        self._contexts = tuple(contexts)
        self._combined = self._scratch = None
        ref = contexts[0]
        capacity = ref.commit_lens.numel()
        if any(
            ctx.spec_query_len != ref.spec_query_len
            or ctx.commit_lens.numel() != capacity
            or (ctx.decay_base_addrs is None) != (ref.decay_base_addrs is None)
            or (ctx.normalized_key_base_addrs is None) != (ref.normalized_key_base_addrs is None)
            for ctx in contexts
        ):
            return
        layers = [self.forward_context[name] for name in names]
        # A mixed set of gate bounds cannot use the same recovery plan.
        if len({getattr(layer, "gate_lower_bound", None) for layer in layers}) != 1:
            return
        try:
            combined = KDARecoverSSMCommitContext.create(
                layers, spec_query_len=ref.spec_query_len, max_num_reqs=capacity, per_layer_indices=True
            )
        except ValueError:
            # Different checkpoint shapes, strides or gate bounds need separate launches.
            return
        self._scratch = page.new_empty((capacity, len(names)))
        self._combined = combined
