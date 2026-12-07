# GLM5.3 A5 Memcache pool watch

The deployment reference is `glm5.3-a5.yaml`. Run the PR #22099-style A/B watch
from the repository root on an otherwise idle eight-NPU A5 host:

```bash
pytest -sv tests/SIT/cases/features/kv_pool/test_glm53_flash_w8a8_mxfp8_memcache_a5.py
```

The test runs Memcache and its local-prefix-cache control, without Mooncake.
It uses the downloaded checkpoint `/home/weight/GLM-5.3-Flash-w8a8-mxfp8`.
TP8, EP, W8A8 quantization, FP8 KV/indexer cache, MTP5, memory utilization 0.7,
max model length 133120, batch token limit 8192, and FULL_DECODE_ONLY graphs
follow the YAML. Serving-only host/port and chat parser switches are omitted
from direct token-ID generation. Transfer is non-layerwise device_urma with
10GB DRAM per client and TEST_MF_TRANSPORT_FULL_MESH=1 on the prepared 26 host.

GLM5.3 has recurrent state. Both legs keep prefix caching enabled for align
mode, and ReplaySSM is disabled. Pool hit rounds and each pool performance
wave reset local cache while preserving the external connector. This is the
hybrid-model protocol used by the Qwen case in PR #22099.

The A5 TP8 FP8 engine configuration selects a 1152-token hybrid cache block;
the test checks that alignment after startup. Accuracy and hit prompts are
about 64K tokens, and the extracted secret must equal 7391. R2/R3 must satisfy
the external-hit lower bound and the unrelated R4 must report zero hits.
MTP remains enabled, so semantic answers are checked without token identity.

Performance uses 65536-token inputs with a shared 58753-token prefix (89.65%)
and unique tails. The target cache hit is 58752 tokens (51 hybrid blocks);
the extra shared token satisfies MTP's local-cache hash lookahead. Both legs
keep the seed at 59904 tokens by shortening its unique tail to 1151 tokens;
otherwise extending the seed shifts the retained recurrent checkpoint.
Both legs use the same inputs and must report the same probe hit count. The common
helper runs two warmup rounds, eight waves of 16
requests at concurrency 16, discards three waves and times five. Pool input
throughput must be at least 85% of the local-cache control. This replaces the
YAML's AISBench workload with the same synthetic A/B method used previously;
the YAML remains a serving and AISBench deployment reference.

Validation artifacts and hardware results are stored outside the repository
under `/home/c00893695/glm53-memcache.*` on 26.

## Validation on 28

### Shared lookahead token with fixed seed length

With 58753 shared tokens and a 1151-token seed tail (59904 total), the full
Memcache A/B test passed: one passed test, 17 warnings, exit code 0, in
478.66 seconds. Both performance probes hit 58752 tokens. Accuracy returned
7391 in both legs; pool R2/R3 each hit 63360 tokens and unrelated R4 passed.
All eight performance waves completed in each leg. Pool throughput was
135619.6 input tokens/s versus 145154.9 for local prefix caching: ratio
0.9343, above the unchanged 0.85 gate. Pool timed waves each reported
940032 external hit tokens (16 requests times 58752).

The run kept FULL_DECODE_ONLY graphs, MTP5, non-layerwise device_urma,
FULL_MESH=1, `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`, and
`HCCL_OP_EXPANSION_MODE=CCU_SCHED`. The previous HCCL timeout and event-sync
crash did not recur in this run. Artifacts on 28:
`/home/c00893695/glm53-memcache-28-shared1-seed.1c54ajqi/`.

### Deferred investigation: divergent token after a shared prefix

A diagnostic on 28 found `num_hash_lookahead_tokens=1` in the no-pool
MTP control. With 58752 shared input tokens followed by different tokens,
both `RequestOutput.num_cached_tokens` and the local-hit metric delta were
zero. Keeping the next token equal restored both counts to 58752; changing
it again returned both to zero. An exact seed repeat also hit 58752.
AscendStore disables core lookahead hashing and retains its separate trailing
block-drop/replay boundary rules, explaining the difference between legs.

This demonstrates a limitation for the observed hybrid-cache workload;
whether the implementation should retain or fall back to earlier recurrent
checkpoints remains open. Sharing one extra token lets the pool comparison
proceed; it does not resolve or validate the divergent-suffix behavior.
Diagnostic artifacts on 28: `/home/c00893695/glm53-b-cache-diag/`, including
`results.json`, `root_cause_analysis.json`, and `diagnose.py`.

With `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` and
`HCCL_OP_EXPANSION_MODE=CCU_SCHED`, the preceding complete A/B run on 28
finished all eight waves in each leg without the previous engine crash.
It failed the equal-hit gate (A=58752, B=0) after 1006.56 seconds, so no
comparable throughput result is claimed for that run. Artifacts:
`/home/c00893695/glm53-memcache-28-ccu.dqtkoxnp/` on 28.

## Validation on 26

YAML parsing, Python syntax, pytest collection and whitespace checks passed.
The shared helper matches the PR version used on 26 (Git blob
`d3ace1ca4b9365928e1da8071fb056b6f4255e9f`).

The full run failed after 759.84 seconds (one failed test, exit code 1).
Target and MTP graph capture completed. The secret answer was 7391; pool
R2/R3 each hit 63360 tokens, and the unrelated-input isolation check passed.
The 16-request performance seed batch then failed before throughput sampling.
The first Python exception was in `kv_transfer.py::_store_boundary_puts`, at
`current_event.synchronize()`: `aclrtSynchronizeEvent` returned 107000 / EE1016
because the event in the stream bound to the model was not supported.
The engine exited and the control leg was skipped. No A/B performance result
is claimed. Graph mode, MTP5, and non-layerwise transfer remain enabled; runtime
model and connector code was not patched to hide the failure.

Artifacts: `/home/c00893695/glm53-memcache.3aggokrt/` on 26. The case snapshot,
test log and A/B report preserve the failure. The failed run's orphan workers
were explicitly cleaned up after pytest reported its result.

### Earlier HCCL failure found in CANN logs

The event exception above was preceded by a communication failure. All eight
rank plogs report a 120-second channel-initialization timeout. The failing
algorithm was `AicpuAllGatherSoleMeshConcur`, requesting 14 channels in
`group_name_3`; an earlier `AicpuAllGatherSoleMesh` used seven channels.
The failed channel table includes mesh and CLOS/superpod addresses.
HcclAllGather returned 9 before both the pool-save thread and the upstream
async-output thread reported event synchronization errors.

The run used the default `HCCL_OP_EXPANSION_MODE=AICPU_TS`. The repository's
GLM5.3 A5 deployment guide specifies `AIV`. A communication algorithm/path
incompatible with the prepared host's connectivity is the leading hypothesis;
the exact topology/HCCL cause is not yet isolated. An identical rerun with
`HCCL_OP_EXPANSION_MODE=AIV` is the next controlled comparison, not a verified
fix. TEST_MF_TRANSPORT_FULL_MESH configures the MemFabric transport and did not
prevent this HCCL algorithm from selecting the additional paths.

Detailed evidence is in `root_cause_analysis.json` in the run directory and
`/root/ascend/log/debug/plog/plog-85288_20261203161014370.log` in the container.

### Same-configuration reproduction

An unchanged-case rerun on 26 reproduced the failure: one failed test, exit
code 1, in 351.68 seconds. FULL target/MTP graph capture, accuracy and the
63360-token R2/R3 hit checks passed again. The 16-request performance seed
batch triggered AicpuAllGatherSoleMeshConcur; all eight ranks timed out while
initializing 14 channels after 120 seconds, followed by 107000 / EE1016 event
errors. The control leg was skipped. This is two failures in two observed
runs of the original configuration, not a guarantee for all executions.

The test file matched the first run's snapshot byte for byte. The topology
hash was unchanged and no AIV override was introduced. The failed run's
orphan workers were cleaned up. Artifacts and per-rank HCCL evidence are under
`/home/c00893695/glm53-memcache-repro.at87bujc/` on 26.

### No-pool control

A diagnostic run invoked the original case's B-leg builder and accuracy
callback, followed by the shared helper's local-hit and identical performance
seed/warmup/wave routine. It asserted that `kv_transfer_config` was None;
Memcache was not started. TP8, MTP5, FULL_DECODE_ONLY and default HCCL mode
were retained. Accuracy and local caching passed (64512 local hit tokens).

The same 16-request seed batch failed: all eight ranks timed out establishing
14 HCCL channels, followed by event synchronization errors and engine death.
Pytest reported one failure, exit code 1, in 344.42 seconds. Memcache is
therefore not required to trigger this failure. Logs, the diagnostic wrapper
and per-rank HCCL evidence are under `/home/c00893695/glm53-no-pool.smz9mtn_/`
on 26. The topology hash was unchanged.
