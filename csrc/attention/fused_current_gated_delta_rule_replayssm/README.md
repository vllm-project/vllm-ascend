# Fused Current Gated Delta Rule ReplaySSM (`FusedCurrentGatedDeltaRuleReplayssm`)

Ascend C single-kernel Fused Mode B ReplaySSM operator for Gated Delta Network (GDN)
speculative decoding (MTP) on Ascend 910B (A2) and Ascend 910_93 (A3).

## Design Summary

- **1 Checkpoint State Slot + 2-Bank Small Delta Window**: Replaces `mtp` full state slots
  with 1 full checkpoint slot (`state_ref`) plus a compact 2-bank per-token rank-1 delta
  window (`d_window_ref`, `k_window_ref`, `decay_window_ref`) of length `W = mtp`.
- **Fused Prev-Commit + Read-Only Verify (1R + 1W)**:
    - Phase 1 materializes the previous step's accepted prefix `[0, prev_accepted_tokens)`
    from `prev_bank` into `state_ref` using suffix-decay fusion and writes the updated
    checkpoint in place (`1W`).
    - Phase 2 runs read-only speculative verification over the current `mtp` candidate tokens
    using 1D Gram-matrix replay and writes new rank-1 deltas into `1 - prev_bank`.
    - Setting `actual_seq_lengths[b] = 0` performs an in-place checkpoint flush before
    request completion, preemption, or external state consumption.
- **In-Kernel Preprocessing & Strided QKV**: Supports zero-copy strided QKV views,
  in-kernel Q/K L2Norm, softplus gating (`-exp(A_log) * softplus(a + dt_bias)`),
  beta sigmoid, FP32/BF16 state, FP32/BF16 `dt_bias`, and full ACLGraph/NPUGraph capture.
- **Compile-Time Specialized Fast Path (`TilingKey 2/3`)**: Specializes the standard
  `dk=128` fused GDN path with batched 3-barrier Super-Gram + L2Norm, fitting the hot
  kernel inside the 32 KiB L1 I-Cache (`~30.5 KiB`).

## PyTorch Operator

Registered under `torch.ops._C_ascend`:

- `torch.ops._C_ascend.npu_fused_current_gated_delta_rule_replayssm(...) -> Tensor`
- `torch.ops._C_ascend.npu_fused_current_gated_delta_rule_replayssm_out(..., out) -> Tensor`
