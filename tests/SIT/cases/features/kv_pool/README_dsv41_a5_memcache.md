# DSV4.1 A5 Memcache pool watch

The deployment reference is `dsv41-a5.yaml`. Its Memcache case and the
PR-style test use non-layerwise transfer with graph execution. The test is
`test_dsv41_flash_fp8_memcache_a5.py`; it does not run Mooncake.

Run from the repository root on an otherwise idle eight-NPU A5 host:

```bash
pytest -sv tests/SIT/cases/features/kv_pool/test_dsv41_flash_fp8_memcache_a5.py
```

The default checkpoint is `/home/weight/DeepSeek-V4.1-Flash-1017`. The existing
`DEEPSEEK_V41_MODEL_PATH` setting can select another checkpoint location.
Deployment settings retained from the YAML include DP8 x TP1, EP, the
`deepseek_v4_fp8` quantizer, five DSpark draft tokens, CPU-offloaded Engram with
DP shared memory, `FULL_DECODE_ONLY`, a 128-token block size, and non-layerwise
Memcache with device_urma and 10GB of DRAM per client.

The prepared 26 host has no super-plane. The test sets the existing MemFabric
switch `TEST_MF_TRANSPORT_FULL_MESH=1` to use its die1 full-mesh transport.

The test reuses the shared A/B helpers from PR #22099. The prepared 26 checkout
also carries that PR's DP runner log and process-tree cleanup patch. The case
requires the PR helper arguments `perf_shared_tokens`, `perf_seed_block_tokens`,
and `perf_assert_equal_hits`, which are available in the merged PR helper.

Each engine start runs accuracy, hit checks, and performance sampling. All
eight DP replicas must recover the secret number 7391. The pool leg repeats
the same long input for R1/R2/R3, requires the external-hit lower bound in R2
and R3, then checks zero external hits for an unrelated R4 input. DSpark stays
enabled, so the case checks the semantic secret answer instead of asserting
identical draft-dependent token streams within or across engines.

Performance requests have 65,536 input tokens: a shared 59,008-token prefix
(90.04%) and a different tail for each request. Both legs must report the same
probe hit count. The shared runner uses concurrency 16, two warmup rounds,
eight waves, and discards the first three waves. Pool input throughput must be
at least 85% of the local-prefix-cache control. DP metrics are summed over
ranks; a one-prompt probe is also replayed on otherwise idle ranks to keep EP
collectives synchronized, so its metric delta is aggregated across replicas.

Pool service ports are allocated dynamically. The lookup RPC setting follows
the PR. Host/port, chat tool-selection and parser switches from the serving
YAML are not needed by the direct token-ID generation runner.

Validation records and hardware results are stored next to each run's log,
outside the repository, under `/home/c00893695/dsv41-memcache.*`.

## Validation on 26

The historical runs below used layerwise Memcache. They do not validate the
current non-layerwise configuration. The current test explicitly sets
`enforce_eager=False`; the serving YAML has no `--enforce-eager` flag.

Python compilation, YAML parsing, tokenizer loading and pytest collection
passed. The run without full mesh was interrupted after peer connections
remained pending. With `TEST_MF_TRANSPORT_FULL_MESH=1`, all eight devices opened
their transport endpoints and registered their KV caches across ranks.

The full-mesh run then failed during graph capture, before accuracy/hit/perf:

```text
mixed_quant_attention.py:271 -> wait_for_device_metadata(...)
device_metadata.py:149 -> RuntimeError: No device metadata submission is in flight
```

Pytest reported one failed test, exit code 1, in 496.78 seconds. The control
leg was skipped after pool-leg startup failed. No pool throughput or accuracy
result is claimed. Runtime model/attention code was not modified.

Full-mesh run log and A/B failure report:
`/home/c00893695/dsv41-memcache-mesh.BsSWCQ/`.
The initial transport-wait log is under
`/home/c00893695/dsv41-memcache.jrWXKa/`.

The full format script timed out while initializing its GitHub-hosted Ruff
hook environment (exit 124). Python compilation and whitespace checks passed;
no successful full lint run is claimed.

## Non-layerwise graph validation on 26

With `use_layerwise=False`, `enforce_eager=False`, `FULL_DECODE_ONLY`, and
`TEST_MF_TRANSPORT_FULL_MESH=1`, the full A/B test passed: one test, exit code
0, in 1121.07 seconds. Both legs completed FULL graph capture. All eight DP
replicas returned the secret 7391 in both legs, and hit/isolation checks passed.
Pool R2/R3 each reported 524,288 aggregate hit tokens. The performance probe
reported 472,064 aggregate hit tokens for each leg (59,008 per replica).

Pool input throughput was 420,914.5 tok/s versus 452,408.6 tok/s for the local
prefix-cache control, a ratio of 0.9304 against the 0.85 gate. These are the
64K input-token throughput measurements defined by the shared A/B helper.

Logs, the case snapshot, the extracted A/B report and validation summary are
under `/home/c00893695/dsv41-memcache-nonlayer.ll5zs2xa/` on 26. All eight NPUs
had no running processes after completion; the topology file hash was unchanged.
Shutdown emitted resource-tracker warnings; pytest exited successfully.
