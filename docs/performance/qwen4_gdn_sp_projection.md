# GDN sequence-parallel AllGather/projection fusion

Depends on the packed BF16 projection change (#28990). This branch includes
that prerequisite; both draft PRs target main. Rebase this PR after the first
one merges to obtain only the incremental changes.

Enable `enable_fused_gdn_projection=true` and `enable_gdn_sp_projection=true`
in additional_config. The second flag defaults false. The Ascend decoder keeps
its HC-mixed input local until the packed GDN projection custom op; this avoids
performing an AllGather before the fused primitive can see the SP shard.
Original PLE, HC, auxiliary taps and MLP SP control flow are preserved.

Initial qualified-shape contract: inference only, A3, TP4, DP/PP/PCP/DCP1, no
LoRA, quantization or speculative model; BF16 [local_rows,2048] input and
[3088,2048] packed weights, 2049..4096 local rows, exact pure Prefill coverage.
At load time the second flag keeps the derived packed weight in ND format on
every rank, even when other linears use NZ. Do not change this layout policy
on a live captured model. The original checkpoint parameters are unchanged.

Use comm_mode=ai_cpu because that was the mode numerically qualified in the
historical project. Decode, mixed/padded/unknown metadata, capture and other
shapes use the original gather -> trim -> linear inside the custom op. Capture
is not an assertion of pure Prefill. Host scheduler metadata, shard shape and
layout must be consistent across TP ranks; heterogeneous rank admission is not
supported. No decision reads device tensor values. This is not an autograd op.

Historical same-service 20-request screen: TTFT P90 507.892 -> 487.970 ms;
13080-row local primitive 1021.19 -> 890.61 us. These are old project results,
not measurements of this port. The full-100 TTFT P90 486.488 ms additionally
included the separate MoE asynchronous dispatch change.

Local metadata admission and mocked routing tests, syntax and lint are useful
checks only. Required before readiness: four-rank eager/compile/ACLGraph and
MRoPE, ND/NZ, padded/mixed fallback checks; numerical/model accuracy and current
main AISBench TTFT/TPOT. Reload and sleep/wake need explicit qualification.
