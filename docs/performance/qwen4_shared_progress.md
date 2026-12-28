# Independent shared-expert progress

Set `enable_independent_shared_expert: true` alongside
`multistream_overlap_shared_expert: true` and `enable_shared_expert_dp: true`.
The new switch defaults to false. Initial scope is Qwen4Exp A3 BF16 MC2, TP=EP=4,
DP=PCP=DCP=PP=1, sequence parallel, pure target Decode with 1-4 active tokens,
no quantization, LoRA, EPLB or speculation. Other modes preserve all stage events.
Hidden width and layer count are not hard-coded.

The shared branch is already on a separate stream. The optimization removes
three optional throttling milestones on the routed path: before dispatch,
before GMM2 and before combine. Their absence uses the existing independent
shared MLP behavior also used by opaque fused routed implementations. Shared
input readiness, router readiness, routed-finalize dependencies, cross-stream
activation lifetime management and the final output stream join are unchanged.
This does not disable EP, change shared-expert DP or alter routing arithmetic.
No global event monkey patch or mutable per-call global policy is introduced.

Historical evidence is a small 8-request, 128-output screen: TPOT P90
13.481 -> 13.371 ms. It is not independent full-100 acceptance and is not a
current-main NPU measurement. Run current-main multi-rank eager/graph validation,
stream-lifetime and overlap traces, full-100 TTFT/TPOT and accuracy before
ready-for-review. In particular, stage-event removal is a scheduling tradeoff:
more concurrent Vector work may regress other token counts or hardware.

Other model runners may consume routed stage events for latent-projection
dependencies. They are explicitly excluded even with otherwise matching BF16
shapes; expanding coverage requires a per-runner dependency audit.
