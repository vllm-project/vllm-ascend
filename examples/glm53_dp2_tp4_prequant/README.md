# GLM-5.3 DP2×TP4 prequantized domain dispatch

This opt-in candidate keeps the b1 Decode topology: eight ranks, two TP4
replicas, EP8 and two four-rank UB domains. Source BF16 activations are
quantized once using `npu_dynamic_mx_quant(round_mode="round")`. The lane
exchange carries FP4 storage, E8M0 scale bytes, expert IDs and FP32 routing
weights. Island MC2 dispatch consumes these with `quant_mode=0`. Island
combine and the lane ReduceScatter use BF16.

## Configuration

Merge `config-overlay.json` into the original b1 launch configuration. Its
`additional-config` object is a partial overlay, not a complete replacement.
Keep the original model paths, five-step MTP, draft eager mode, KV cache
dtype and graph capture sizes. Apply this candidate only on the Decode
consumer. Besides the example DP2×TP4 layout, the prequantized dispatch
accepts local EP8 and EP16 layouts such as DP8×TP1 and DP8×TP2. It rejects
distributed DP, context or pipeline parallelism, Ray and elastic EP. Before
initializing the domain communicators, workers verify that the actual
physical chips form ordered, aligned four-chip UB domains, including
domains shared by multiple DP engines.

For hidden width 6144 and top-k 8, each fixed-capacity row contains 3072
FP4 bytes, 192 E8M0 bytes and 64 router bytes: 3328 bytes in total. Invalid
routes use the zero expert and zero weight. Padding rows are still sent;
this is fixed-capacity exchange, not row compaction. The dispatcher uses
the candidate for 256 experts, width 6144, top-k 8, at most 96 local rows,
and MXFP4 dispatch with cumulative expert token counts. Batches that
qualify for domain transport but lack the FP4 output dtype use the BF16
domain path.

## Local verification

Install PyTorch 2.10.0, NumPy and pytest in a Python 3.12 environment, then
run from the repository root:

```bash
python -m pytest -q tests/standalone/test_glm53_prequant_config.py tests/standalone/test_glm53_prequant_transport.py
python tests/standalone/verify_glm53_prequant_collectives.py --ep-size 8
python tests/standalone/verify_glm53_prequant_collectives.py --ep-size 16
```

The first command executes the configuration predicates and production
Triton packet bodies through a CPU vector interpreter. The packet oracle
checks every byte, source-domain ordering, active masks, MC2 arguments and
dispatch/combine metadata pairing. Native quantization and MC2 arithmetic
are replaced by explicit CPU test doubles. The Gloo commands verify lane
AllToAll and BF16 ReduceScatter with eight and sixteen CPU processes,
while keeping the same packet interpreter.

These checks do not establish native Triton compilation, NPU graph replay,
FP4 quantization accuracy, MC2 numerical equivalence or TPOT improvements.

## Required device validation when the server is available

Keep server operations paused until availability is confirmed. First verify
the actual device rank mapping and source packet bytes with native
NPU quantization/Triton. Exercise native dispatch, GMM1/GMM2 and BF16 combine
on mixed, padded and inactive batches, including captured graph replay.
Compare numerical results with both b1 and original AllGather.

Then run fixed 131072-input/1024-output C16 and C32 loads against same-window
b1 controls, changing only the prequantization switch. Also pair against
the original branch baseline for the overall 15% target. Keep five-step
MTP, frozen inputs and graph sizes unchanged; record TPOT, tails, request
success, model accuracy and final service restoration. No device result is
implied by this candidate's local tests.
