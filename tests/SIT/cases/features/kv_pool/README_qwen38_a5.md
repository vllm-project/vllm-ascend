# A5 Qwen3.8 pool watch

Run from /vllm-workspace/vllm-ascend:

```bash
ASCEND_RT_VISIBLE_DEVICES=2 pytest -sv tests/SIT/cases/features/kv_pool/test_qwen38_27b_w8a8_mxfp8_a5.py
```

Use `-k mooncake` or `-k memcache` to select a backend. The test uses the local
/home/weight/Qwen3.8-27B-w8a8-mxfp8 checkpoint (override with the existing
QWEN38_DENSE_MODEL setting), TP1, and 896-token cache alignment. The alignment
was measured on this checkpoint/topology. The original 128K YAML is unchanged.

The shared helper is synchronized unchanged from PR #22099 commit
548d6796f1f99508376e10e78f958171debf43f3. Each backend runs pool and local-cache
control legs: accuracy, repeated-prefix hits and output identity, unrelated-key
miss, then 64K performance inputs with a 59,136-token shared prefix and unique
tails. Performance uses concurrency 16 and eight waves, discarding the first
three, and requires pool/control throughput >= 0.85 and equal probe hit tokens.
Memcache retains device_urma/layerwise and Mooncake retains non-layerwise mode.

## Latest full retest on 26: PASS

Both backend cases passed in 1510.79 seconds; pytest exit code 0.

| Backend | Pool input tok/s | Local input tok/s | A/B ratio | Result |
| --- | ---: | ---: | ---: | --- |
| Mooncake | 39,188.3 | 39,918.2 | 0.9817 | PASS |
| Memcache | 39,274.4 | 39,843.8 | 0.9857 | PASS |

Both backends reported 65,408 external-hit tokens in R2/R3 and answered the
secret correctly. Both performance probes reported 59,136 hit tokens in each
leg. Output identity, unrelated-key isolation and per-wave external-hit gates
passed. The topology checksum stayed unchanged for the entire run. No NPU
process remained after completion.

Logs, JSON-lines report and versioned validation summary:
/home/c00893695/pool-watch-retest.SBPQ0U/

The run emitted deprecation warnings and a multiprocessing semaphore cleanup
warning at shutdown; pytest still exited 0. No runtime or driver changes were
made during this retest.

## Initial validation on 195.121.10.26

Python compilation, whitespace checking and collection of both cases passed.
The full run completed with one pass and one failure:

- Mooncake: PASS. R2/R3 external hits 65,408 tokens, secret answer 8.
  Performance probe: 59,136 tokens in both legs. Pool throughput 39,148.4 tok/s;
  control 39,800.9 tok/s; ratio 0.9836.
- Memcache: ENV_BLOCKED during store initialization. HcommEndpointCreate
  returned 4 for device_urma/UBC_CTP on physical device 2. The engine did not
  reach accuracy/hit/performance checks. A model-free store probe reproduced
  this failure; traced device opens succeeded, so missing UB nodes have not
  been established as the cause. No driver/device permission changes were made.

Full test log: /home/c00893695/pool-watch.tTfqgq/pytest.log
JSON-lines report: /home/c00893695/pool-watch.tTfqgq/pool_ab_report.jsonl
Store probe: /home/c00893695/memcache-init-probe.log

The shared helper warns instead of failing immediately on a failed local-cache
reset. Qwen disables cross-leg token identity, but checks within-pool output
identity. R1 is not guaranteed cold because accuracy sent the same secret prompt.

## Memcache initialization follow-up

The device-side HCCP log identified the earlier failure as
`urma_get_device_by_eid failed, errno:19`, for EID ending df324b02.
The host /etc/hccl_rootinfo.json was updated after that run; its physical
device 2 address now ends df314b01, and the container sees the same file.
A fresh model-free store probe with the updated configuration succeeded:
`device_urma OpenDevice success`, `MEMCACHE_INIT_RESULT 0`.
Probe log: /home/c00893695/memcache-init-probe-current.log.
The image, memcache version, libascend_hal.so and libhcomm.so matched the
working host 28, so no library replacement or device-permission change was
required. The later full model retest passed for Memcache; see the full retest
results above.
