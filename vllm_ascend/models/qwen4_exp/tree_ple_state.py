# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""PLE state transactions for eager Qwen4 tree verification."""

from copy import copy

import torch

from .tree_apc import ple_linear_timeline, ple_prefix_window
from .tree_ple import accepted_ple_prefix, tree_ple_convolution


class Qwen4PLETreeTransaction:
    def __init__(self, tree, *, use_fused_convolution=False):
        if type(use_fused_convolution) is not bool:
            raise ValueError("use_fused_convolution must be bool")
        self.tree = tree
        self.use_fused_convolution = use_fused_convolution
        self.pending = []
        self.pending_groups = []

    def verify_reference(
        self, layer, dispatch, *, inputs, residual, outer_residual, metadata, conv_state, conv_weights
    ):
        tree = self.tree
        self.pending.clear()
        self.pending_groups.clear()
        # Snapshot before the ordinary dispatcher writes speculative history.
        # Its non-speculative prefill/decode paths remain authoritative.
        saved = []
        starts = tree.batch.query_start_loc_np
        for row, count in enumerate(tree.counts_host):
            if count <= 0:
                continue
            start, stop = int(starts[row]), int(starts[row + 1])
            # PLE metadata packs spec requests in original batch order.
            spec_row = sum(c >= 0 for c in tree.counts_host[:row])
            slot = metadata.spec_state_indices_tensor[spec_row : spec_row + 1].long()
            prefix = conv_state.index_select(0, slot)[:, : layer.conv_state_len].clone()
            if getattr(tree, "prefix_caching", False):
                prefix = ple_prefix_window(
                    conv_state.index_select(0, slot),
                    layer.conv_state_len,
                    metadata.num_accepted_tokens[spec_row : spec_row + 1],
                )
            x = inputs[start:stop].unsqueeze(0).clone()
            parents = tree.batch.spec_tree_parents[row : row + 1, : stop - start].long()
            old_residual = residual[start:stop].clone()
            outer = None if outer_residual is None else outer_residual[start:stop].clone()
            saved.append((row, start, stop, slot, prefix, x, parents, old_residual, outer))
        dispatch(
            inputs=inputs,
            residual=residual,
            outer_residual=outer_residual,
            metadata=metadata,
            conv_state=conv_state,
            conv_weights=conv_weights,
        )
        for row, start, stop, slot, prefix, x, parents, old_residual, outer in saved:
            output = tree_ple_convolution(x, parents, prefix, conv_weights, layer.short_conv_dilation)[0]
            if outer is not None:
                output = outer + (old_residual + output).to(residual.dtype)
            residual[start:stop].copy_(output)
            # No branch becomes committed before rejection sampling decides.
            state = conv_state.index_select(0, slot)
            state[:, : layer.conv_state_len].copy_(prefix)
            conv_state.index_copy_(0, slot, state)
            self.pending.append((row, slot, prefix, x, conv_state))

    @staticmethod
    def _metadata_view(metadata, **updates):
        view = copy(metadata)
        for name, value in updates.items():
            setattr(view, name, value)
        return view

    def _tree_output(self, layer, inputs, parents, prefix, weights, residual, outer_residual):
        """Compute once; fused output already contains both residual additions."""
        if self.use_fused_convolution:
            from vllm_ascend.ops.ple_tree_triton import tree_ple_fused

            return tree_ple_fused(
                inputs,
                parents,
                prefix,
                weights,
                layer.short_conv_dilation,
                residual=residual.unsqueeze(0) if outer_residual is not None else None,
                outer_residual=outer_residual.unsqueeze(0) if outer_residual is not None else None,
            )[0]
        output = tree_ple_convolution(inputs, parents, prefix, weights, layer.short_conv_dilation)[0]
        if outer_residual is not None:
            output = outer_residual + (residual + output).to(residual.dtype)
        return output

    def _verify_grouped(self, layer, *, inputs, residual, outer_residual, metadata, conv_state, conv_weights):
        """Pure-spec real requests only; preserve actual request/slot order.

        As with the native batched speculative writeback, writable request
        state slots belong to distinct requests. Request padding is excluded
        by counts_host/query_start_loc, not by inspecting device tensor values.
        """
        from vllm_ascend.ops.ple_tree_triton import tree_ple_fused

        tree = self.tree
        starts = tree.batch.query_start_loc_np
        by_width = {}
        for row in range(len(tree.counts_host)):
            start, stop = int(starts[row]), int(starts[row + 1])
            by_width.setdefault(stop - start, []).append((row, start, stop))
        for width, members in by_width.items():
            rows = torch.tensor([row for row, _start, _stop in members], dtype=torch.long, device=inputs.device)
            tokens = torch.tensor(
                [token for _row, start, stop in members for token in range(start, stop)],
                dtype=torch.long,
                device=inputs.device,
            )
            slots = metadata.spec_state_indices_tensor.index_select(0, rows).long()
            state = conv_state.index_select(0, slots)
            if getattr(tree, "prefix_caching", False):
                prefix = ple_prefix_window(
                    state, layer.conv_state_len, metadata.num_accepted_tokens.index_select(0, rows)
                )
            else:
                prefix = state[:, : layer.conv_state_len].clone()
            shape = (len(members), width, inputs.shape[-1])
            x = inputs.index_select(0, tokens).view(shape)
            parents = tree.batch.spec_tree_parents.index_select(0, rows)[:, :width].long()
            old = residual.index_select(0, tokens).view(shape) if outer_residual is not None else None
            outer = outer_residual.index_select(0, tokens).view(shape) if outer_residual is not None else None
            output = tree_ple_fused(
                x, parents, prefix, conv_weights, layer.short_conv_dilation, residual=old, outer_residual=outer
            )
            residual.index_copy_(0, tokens, output.reshape(-1, inputs.shape[-1]))
            self.pending_groups.append((rows, slots, prefix, x, conv_state))

    def verify(self, layer, dispatch, *, inputs, residual, outer_residual, metadata, conv_state, conv_weights):
        """Dispatch ordinary rows once; tree rows never enter stock spec conv.

        Compact gathers retain the upstream non-speculative request ordering,
        query lengths, state slots, initial-state flags and checkpoint metadata.
        Root-only speculative requests use an independent one-token spec view,
        preserving the stock speculative state-write semantics.
        """
        tree = self.tree
        self.pending.clear()
        self.pending_groups.clear()
        # Keep mixed/prefill/root-only and default-disabled paths unchanged.
        # counts_host contains real requests only; trailing padded tokens are
        # never included in grouped gather/scatter indices.
        if (
            self.use_fused_convolution
            and len(tree.counts_host) > 1
            and not getattr(tree.batch, "is_dummy", False)
            and all(count > 0 for count in tree.counts_host)
        ):
            self._verify_grouped(
                layer,
                inputs=inputs,
                residual=residual,
                outer_residual=outer_residual,
                metadata=metadata,
                conv_state=conv_state,
                conv_weights=conv_weights,
            )
            return
        starts = tree.batch.query_start_loc_np
        ordinary_rows = []
        root_rows = []
        root_spec_rows = []
        spec_row = 0
        for row, count in enumerate(tree.counts_host):
            start, stop = int(starts[row]), int(starts[row + 1])
            if count < 0:
                ordinary_rows.extend(range(start, stop))
            elif count == 0:
                root_rows.append(start)
                root_spec_rows.append(spec_row)
            if count >= 0:
                spec_row += 1

        def run_compact(rows, view):
            indices = (
                rows if isinstance(rows, torch.Tensor) else torch.tensor(rows, dtype=torch.long, device=inputs.device)
            )
            indices = indices.long()
            compact_residual = residual.index_select(0, indices)
            dispatch(
                inputs=inputs.index_select(0, indices),
                residual=compact_residual,
                outer_residual=None if outer_residual is None else outer_residual.index_select(0, indices),
                metadata=view,
                conv_state=conv_state,
                conv_weights=conv_weights,
            )
            residual.index_copy_(0, indices, compact_residual)

        if ordinary_rows:
            ordinary = self._metadata_view(
                metadata,
                num_actual_tokens=len(ordinary_rows),
                num_spec_decodes=0,
                num_spec_decode_tokens=0,
                spec_sequence_masks=None,
                spec_token_indx=None,
                non_spec_token_indx=None,
                query_start_loc=metadata.non_spec_query_start_loc,
            )
            ordinary_indices = getattr(metadata, "non_spec_token_indx", None)
            run_compact(ordinary_rows if ordinary_indices is None else ordinary_indices, ordinary)
        if root_rows:
            root_indices = torch.tensor(root_spec_rows, dtype=torch.long, device=inputs.device)
            root = self._metadata_view(
                metadata,
                num_actual_tokens=len(root_rows),
                num_prefills=0,
                num_decodes=0,
                num_prefill_tokens=0,
                num_decode_tokens=0,
                num_spec_decodes=len(root_rows),
                num_spec_decode_tokens=len(root_rows),
                spec_query_start_loc=torch.arange(len(root_rows) + 1, dtype=torch.int32, device=inputs.device),
                spec_state_indices_tensor=metadata.spec_state_indices_tensor.index_select(0, root_indices),
                num_accepted_tokens=metadata.num_accepted_tokens.index_select(0, root_indices),
                checkpoint=None,
            )
            run_compact(root_rows, root)

        spec_row = 0
        for row, count in enumerate(tree.counts_host):
            if count < 0:
                continue
            current_spec_row = spec_row
            spec_row += 1
            if count == 0:
                continue
            start, stop = int(starts[row]), int(starts[row + 1])
            slot = metadata.spec_state_indices_tensor[current_spec_row : current_spec_row + 1].long()
            prefix = conv_state.index_select(0, slot)[:, : layer.conv_state_len].clone()
            if getattr(tree, "prefix_caching", False):
                prefix = ple_prefix_window(
                    conv_state.index_select(0, slot),
                    layer.conv_state_len,
                    metadata.num_accepted_tokens[current_spec_row : current_spec_row + 1],
                )
            x = inputs[start:stop].unsqueeze(0).clone()
            parents = tree.batch.spec_tree_parents[row : row + 1, : stop - start].long()
            output = self._tree_output(
                layer,
                x,
                parents,
                prefix,
                conv_weights,
                residual[start:stop],
                None if outer_residual is None else outer_residual[start:stop],
            )
            residual[start:stop].copy_(output)
            self.pending.append((row, slot, prefix, x, conv_state))

    def commit(self, path, num_sampled):
        for rows, slots, prefix, inputs, cache in self.pending_groups:
            state = cache.index_select(0, slots)
            selected = path.index_select(0, rows)[:, : inputs.shape[1]]
            if getattr(self.tree, "prefix_caching", False):
                timeline = ple_linear_timeline(inputs, prefix, selected)
                state[:, : timeline.shape[1]].copy_(timeline)
            else:
                state[:, : prefix.shape[1]].copy_(
                    accepted_ple_prefix(inputs, prefix, selected, num_sampled.index_select(0, rows))
                )
            cache.index_copy_(0, slots, state)
        self.pending_groups.clear()
        for row, slot, prefix, inputs, cache in self.pending:
            state = cache.index_select(0, slot)
            if getattr(self.tree, "prefix_caching", False):
                timeline = ple_linear_timeline(inputs, prefix, path[row : row + 1, : inputs.shape[1]])
                state[:, : timeline.shape[1]].copy_(timeline)
                cache.index_copy_(0, slot, state)
                continue
            state[:, : prefix.shape[1]].copy_(
                accepted_ple_prefix(inputs, prefix, path[row : row + 1, : inputs.shape[1]], num_sampled[row : row + 1])
            )
            cache.index_copy_(0, slot, state)
        self.pending.clear()
