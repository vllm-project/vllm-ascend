# SPDX-License-Identifier: Apache-2.0
from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger

from vllm_ascend.worker.v2.spec_decode.tree.acceptance import TreeAcceptance

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState

logger = init_logger("vllm." + __name__)


def _tensor_view(tensor):
    return tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device


class TreeCommitCoordinator:
    """Commit accepted token caches and stage recurrent state on one stream."""

    def __init__(self, runner, model_state: "AscendTreeMambaHybridModelState"):
        self.runner = runner
        self.compactor = runner.tree_kv_compact
        self.model_state = model_state
        self.query_len = runner.speculator.tree_shape.target_verification_width
        # Fused [KV-compact + state-postprocess + compact-queries] graphs,
        # one per num_reqs; sizes without one run the phases eagerly.
        self._merged_graphs: dict[int, Any] = {}
        self._merged_staged = False
        model_state.tree_graph_stats = runner.speculator.tree_graph_stats

    def commit(self, idx_mapping, acceptance: TreeAcceptance, *, num_rejected) -> None:
        self.model_state.stage_tree_acceptance(acceptance, num_rejected)
        self.compactor.run(idx_mapping, acceptance)

    def compact_queries(self, tensors, query_start_loc, path_node_ids, active, positions) -> None:
        """Prepare accepted hidden/aux rows and positions for the next draft."""
        from vllm_ascend.worker.v2.spec_decode.tree.kv_layout import compact_accepted_query_rows

        compact_accepted_query_rows(tensors, query_start_loc, path_node_ids, active, positions)

    # ------------------------------------------------------------------
    # Fused commit+prep graph (KV compact -> state postprocess -> compact
    # queries), replayed once at propose start where compact_queries ran.
    # ------------------------------------------------------------------

    def _merged_eligible(self, input_batch, tensors) -> bool:
        if input_batch.num_reqs not in self._merged_graphs:
            return False
        if not self._merged_staged:
            return False
        return self._query_segment_eligible(input_batch, tensors)

    def _query_segment_eligible(self, input_batch, tensors) -> bool:
        """The query segment only compacts the target FULL graph's persistent
        output rows in place; anything else runs the phases eagerly."""
        # These fields are scheduler-owned CPU metadata, never device values.
        if input_batch.has_prefill:
            return False
        num_reqs = input_batch.num_reqs
        if num_reqs < 1 or input_batch.is_prefilling_np[:num_reqs].any():
            return False
        if input_batch.num_tokens != num_reqs * self.query_len:
            return False
        if not (input_batch.num_scheduled_tokens[:num_reqs] == self.query_len).all():
            return False
        # FULL metadata may include additional query offsets for padded rows.
        qsl = input_batch.query_start_loc_np[: num_reqs + 1]
        if qsl.shape != (num_reqs + 1,) or qsl[0] != 0:
            return False
        if not ((qsl[1:] - qsl[:-1]) == self.query_len).all():
            return False

        desc = input_batch.tree_target_graph_desc
        manager = self.runner.cudagraph_manager
        if (
            desc is None
            or desc.cg_mode != CUDAGraphMode.FULL
            or desc.uniform_token_count != self.query_len
            or desc.num_reqs != input_batch.num_reqs_after_padding
            or desc.num_tokens != input_batch.num_tokens_after_padding
            or desc.num_tokens != desc.num_reqs * self.query_len
            or manager is None
            or desc not in manager.graphs
            or manager.hidden_states is None
        ):
            return False

        # Only compact the target graph's actual persistent output rows in
        # place; the captured graph reads exactly those addresses.
        graph_outputs = (manager.hidden_states, *manager.aux_hidden_states)
        return len(tensors) == len(graph_outputs) and all(
            _tensor_view(tensor) == _tensor_view(output[: desc.num_tokens])
            for tensor, output in zip(tensors, graph_outputs)
        )

    def stage_merged(self, idx_mapping, acceptance: TreeAcceptance, num_rejected, num_sampled) -> bool:
        """Stage this step's ⑥⑦ inputs for the fused graph at propose time.

        Returns False when no fused graph exists for this batch size,
        keeping the eager commit path. The InputBatch-dependent eligibility
        is decided later, at propose time in run_merged_prep, where the
        InputBatch is available.
        """
        if acceptance.active.shape[0] not in self._merged_graphs:
            return False
        # ⑥ staging; stage_tree_acceptance also computes the cursor and the
        # tree-row mask into the model state's Python attributes.
        self.model_state.stage_tree_acceptance(acceptance, num_rejected)
        self.model_state.arm_tree_pp_deferred(
            idx_mapping,
            num_sampled,
            self.model_state._tree_resume_state_cursor,
            self.model_state._tree_path,
            self.model_state._tree_is_tree_row,
        )
        # ⑦ staging (snapshots pre-increment num_computed internally).
        self.compactor.stage(idx_mapping, acceptance)
        self._merged_staged = True
        return True

    def run_merged_prep(self, input_batch, tensors) -> bool:
        """Run the fused ⑦⑥① graph at propose start.

        Returns True when the fused graph replayed (the caller must then
        skip the eager compact_queries). When the fused graph cannot run,
        any staged ⑥⑦ inputs are flushed eagerly so the step still commits.
        """
        if not self._merged_eligible(input_batch, tensors):
            self._flush_staged_eager()
            return False
        self._merged_graphs[input_batch.num_reqs].replay()
        self.model_state.tree_graph_stats.record_replay("merged")
        self._merged_staged = False
        self.model_state.clear_tree_pp_deferred()
        return True

    def _flush_staged_eager(self) -> None:
        if not self._merged_staged:
            return
        self._merged_staged = False
        self.compactor.run_staged()
        self.model_state.flush_tree_pp_deferred()

    def _target_output_tensors(self, num_reqs: int):
        """The target graph's persistent output rows the query segment reads."""
        manager = self.runner.cudagraph_manager
        num_tokens = num_reqs * self.query_len
        tensors = [manager.hidden_states[:num_tokens]]
        tensors.extend(a[:num_tokens] for a in manager.aux_hidden_states)
        return tensors

    def capture_merged(self, sizes) -> None:
        """Capture the fused [⑦ compact + ⑥ postprocess + ① query] graph.

        Runs after the target and draft graphs exist: the query segment reads
        the target graph's persistent output rows. A size whose capture fails
        keeps running the phases eagerly.
        """
        if not sizes:
            return
        if self.runner.compilation_config.cudagraph_mode not in (CUDAGraphMode.FULL, CUDAGraphMode.FULL_DECODE_ONLY):
            return
        from vllm.platforms import current_platform

        pool = current_platform.get_global_graph_pool()
        # The graph reads these cache views and the num_computed snapshot by
        # address.
        compactor = self.compactor
        compactor._groups = compactor.bind_groups(compactor)
        compactor._snapshot_num_computed()
        input_buffers = self.runner.input_buffers
        for num_reqs in sizes:
            tensors = self._target_output_tensors(num_reqs)
            try:
                # Dummy-fill every staged input so the capture kernels are
                # masked no-ops on live state (idx -1, empty paths).
                compactor._idx[:num_reqs].fill_(0)
                compactor._path[:num_reqs].fill_(-1)
                compactor._active[:num_reqs].zero_()
                self.model_state.arm_tree_pp_capture()
                qsl = input_buffers.query_start_loc
                positions = input_buffers.positions
                with torch.inference_mode():
                    self._merged_prep_segment(
                        num_reqs, tensors, qsl, positions, compactor._path[:num_reqs], compactor._active[:num_reqs]
                    )
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, pool=pool):
                        self._merged_prep_segment(
                            num_reqs, tensors, qsl, positions, compactor._path[:num_reqs], compactor._active[:num_reqs]
                        )
                self._merged_graphs[num_reqs] = graph
                self.model_state.tree_graph_stats.record_capture("merged")
                self.model_state.clear_tree_pp_deferred()
                logger.info("Captured MegaTree fused commit+prep ACLGraph for %d requests", num_reqs)
            except Exception as exc:
                self._merged_graphs.pop(num_reqs, None)
                self.model_state.clear_tree_pp_deferred()
                logger.warning(
                    "MegaTree fused commit+prep capture failed for num_reqs=%s; "
                    "falling back to eager phases. %s",
                    num_reqs,
                    exc,
                )

    def _merged_prep_segment(self, num_reqs, tensors, qsl, positions, path, active) -> None:
        """The fused sequence, in the segmented phases' original order."""
        # ⑦ accepted-path target KV onto the linear prefix.
        self.compactor._compact(num_reqs)
        # ⑥ recurrent-state commit on the staged buffers.
        stage = self.model_state.tree_pp_stage_buffers()
        self.model_state._postprocess_tree_state_tensors(
            stage["idx"][:num_reqs],
            stage["cursor"][:num_reqs],
            stage["path"][:num_reqs],
            stage["num_sampled"][:num_reqs],
            stage["tree_rows"][:num_reqs],
            stage["num_computed"][:num_reqs],
        )
        # ① accepted query rows onto the linear prefix of the target outputs.
        from vllm_ascend.worker.v2.spec_decode.tree.kv_layout import compact_accepted_query_rows

        compact_accepted_query_rows(tensors, qsl, path, active, positions)
