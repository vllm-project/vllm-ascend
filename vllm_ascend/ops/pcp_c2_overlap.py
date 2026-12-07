# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C2 pooling overlaps the existing PCP collective through graph stream edges."""

import torch


def gather_and_pool_pcp_c2(compressor, kv, scores, metadata, send_rows, prev_indices, gather_rows):
    """Return normalized latent rows and the rank-major gathered projections.

    The worker prepares the shared auxiliary stream before capture. The
    collective callback must make its result ready on the calling stream.
    Every auxiliary fork joins before this function returns. No Python Work
    handle or graph-external event participates in replay.
    """
    main_stream = torch.npu.current_stream()
    pool_stream = getattr(compressor, "_pcp_c2_pool_stream", None)
    if pool_stream is None:
        raise RuntimeError("PCP C2 overlap requires a pool stream prepared before graph capture")
    if kv.shape[0]:
        # The fork precedes the collective, and follows projection/metadata readiness.
        pool_stream.wait_stream(main_stream)
        for tensor in (
            kv,
            scores,
            send_rows,
            prev_indices,
            metadata.c2_ring_metadata,
            compressor.state_cache.kv_cache,
            compressor._ring_pooled,
        ):
            tensor.record_stream(pool_stream)
        with torch.npu.stream(pool_stream):
            compressor.pool_projected(
                kv,
                scores,
                metadata,
                # Phase 1 uses predecessor indices but never loads this carrier.
                prev_rows=send_rows,
                prev_row_indices=prev_indices,
                pool_phase=1,
            )
    gathered = gather_rows(send_rows)
    if kv.shape[0]:
        main_stream.wait_stream(pool_stream)
        latent = compressor.pool_projected(
            kv,
            scores,
            metadata,
            prev_rows=gathered,
            prev_row_indices=prev_indices,
            pool_phase=2,
        )
    else:
        latent = kv.new_empty((0, kv.shape[1]), dtype=torch.bfloat16)
    return latent, gathered
