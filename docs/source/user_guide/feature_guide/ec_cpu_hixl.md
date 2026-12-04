# Experimental ECCPU HIXL transport

`AscendECCPUConnector` can use HIXL registered Host-to-Host READs for encoder
cache transfer. The existing CPU cache, scheduler and Ascend CPU/NPU worker
remain in use. Data still passes through CPU memory on both ends.

This is an experimental backend. Native SDK, NPU correctness, complete E-to-PD
inference and performance validation are pending. No throughput improvement
is claimed.

## Requirements

- An upstream vLLM with `ECCPUScheduler._create_data_transport`,
  `DataTransport.xfer_in_flight` and `DataTransport.region_in_use`, including
  the session/scheduler DMA quarantine behavior. The CPU contract tests used
  vLLM commit `618e6f0c6d30a4cde4a253907521e5d45ab0e194`.
- CANN's official `hixl` Python package and `acl`. The backend does not use the
  private EPLB ctypes binding. Other EC transports do not import HIXL or ACL.
- Registered Host-to-Host direct READ support on the actual cards and link.
  A successful D2D test does not establish H2H support. HIXL async transfers
  do not support relay.

The API mapping follows the CANN 9.1 documentation. Verify the installed binding,
CANN, HDK, card type and link on both participants before use.

## Configuration

On E, use the existing EC producer configuration with this data plane:

```json
{
  "ec_connector": "AscendECCPUConnector",
  "ec_role": "ec_producer",
  "ec_connector_extra_config": {
    "ec_enable_p2p": true,
    "ec_transport": "hixl",
    "ec_cpu_bytes": 1073741824
  }
}
```

Use `ec_consumer` on P/PD. Keep the existing model and request routing setup;
HIXL changes only how the encoder bytes move between CPU caches.

Provide local scheduler resources with `--additional-config`:

```json
{"ec_hixl": {"endpoint": "192.0.2.10:24100", "device": 0, "options": {}}}
```

Replace the example IP with a reachable local address and select a unique
HIXL port per scheduler process. The other instance uses its own endpoint.
`device` is the logical ACL device after visibility mapping. Start with one
scheduler per instance; multi-DP processes need distinct per-process endpoints,
which this backend does not assign automatically.

The existing `ec_transport` EC option selects the backend. The typed Ascend
`ec_hixl` group supplies device, endpoint and SDK initialization options that
the upstream selector does not describe. Unknown keys, invalid ports and
negative devices are rejected. No new environment variables are introduced.
`options` is a string-to-string mapping passed to official HIXL initialization;
hardware-specific resource contents must follow the installed SDK documentation.

## Correctness check

Run `examples/disaggregated_encoder/hixl_host_read.py` in a compatible isolated
NPU environment with both source trees installed. Set the actual interpreter
path and reachable host IPs in the commands below; source the installed CANN
environment first.

Producer:

```bash
/path/to/npu-env/bin/python examples/disaggregated_encoder/hixl_host_read.py producer \
  --device 0 --endpoint 192.0.2.10:24100 --control tcp://192.0.2.10:24101
```

Consumer:

```bash
/path/to/npu-env/bin/python examples/disaggregated_encoder/hixl_host_read.py consumer \
  --device 0 --endpoint 192.0.2.20:24100 --control tcp://192.0.2.10:24101
```

Use `--options` for the target SDK's required resource configuration. The script
checks real mmap bytes for contiguous, reordered, repeated-source and concurrent
READs. Use `--block-bytes` to vary the scale. It has no fake transport fallback
and reports no benchmark bandwidth. Same-host instances require distinct
endpoints and device placement supported by the installed SDK; they do not
validate cross-host reachability or performance.

After this component check, validate complete E-to-PD results, local CPU-cache
hits/evictions, peer restart, timeout and in-flight exit on the target hardware.

## Lifecycle and costs

The scheduler explicitly selects the ACL device, saves its context, and restores
it on native calls. The transport runs on its creating scheduler thread and
consumes additional device runtime resources.

Completed/failed native requests are queried once and their terminal result is
cached. Failed queries remain in progress until DMA termination is confirmed;
the existing upstream session timeout/quarantine logic owns block isolation.
No extra admission policy or notification retry deadline is added. Completed
READs attempt one nonblocking ZMQ completion notification, as in upstream
MoRI-IO; producer pin leases provide the fallback when delivery fails.

Peer restart uses a new metadata generation. Disconnect is deferred until all
locally tracked READs to that peer settle. Connect/Disconnect use synchronous
SDK APIs, so connection changes can delay a scheduler step.

If local DMA remains unsettled, shutdown retains the engine, registration and
mmap until process exit. An exported source mmap is also retained because the
producer has no native handles proving all remote READs ended. This deliberate
prototype limitation holds pinned memory and device resources after connector
shutdown; repeated in-process connector recreation is not recommended. The
upstream owner receives `region_in_use=True` and keeps the mapping alive.
Producer pin leases retain their upstream semantics and are not cancellation.

## SDK references

- [Initialize](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/commlib/hixlug/llmcrv2_42_25.html)
- [TransferAsync](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/commlib/hixlug/llmcrv2_42_36.html)
- [GetTransferStatus](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/commlib/hixlug/llmcrv2_42_37.html)
