# Kimi K3.1 expert offload on A5

Use ModelRunner V2, eager execution and a fixed EP map. The existing K31 streaming loader
keeps its checkpoint reader, topology, communication warm-up and QSFA setup. The plugin owns
expert storage and execution through `vllm_ascend.distributed.expert_transfer`.

## Placement and copies

In this example each rank owns 112 experts. The first 34 remain on the NPU and the other 78
occupy host memory. The two shared buffers each hold all 112 experts in local order.

```json
{
  "expert_offload_config": {
    "enabled": true,
    "residency_policy": "static",
    "num_device_experts": 34,
    "host_allocator": "memfabric",
    "transfer_backend": "memfabric",
    "memfabric_pool_size_gb": 64,
    "num_layer_buffers": 2,
    "prefetch_enabled": true,
    "wrap_prefetch": true,
    "verify_split": true
  }
}
```

| Host allocator | H2D backend | Weight storage |
| --- | --- | --- |
| `torch` | `acl` | Pinned chunks of up to 32 local experts |
| `va0` | `acl` | CANN host allocation with VA flag 0 |
| `linux_hugetlb_2m` | `acl` | Linux HugeTLB pages pinned by `aclrtHostRegisterV2` |
| `memfabric` | `acl` or `memfabric` | One LOCAL pool per worker, with direct checkpoint staging |

For `linux_hugetlb_2m`, set `host_numa_nodes` in logical NPU order after checking the host topology.
For instance, `[1, 0]` places the sources for logical NPU 0 on NUMA node 1 and those for logical NPU 1
on node 0. Account for device visibility and remapping when choosing this list. On each NUMA node
reserve enough 2 MiB pages for all assigned ranks, rounding each weight and scale allocation up
separately. The allocator requires Linux, libnuma and ACL host registration. A missing mapping,
failed NUMA binding or registration error aborts loading. There is no fallback to ordinary pages.

Only the memfabric allocator takes `memfabric_pool_size_gb`. Check that its capacity covers all
staged layers and that the installed runtime supports the chosen backend. With `verify_split`,
an extra 16 MiB per worker lets the loader reuse a single pool buffer for byte checks. Smaller
pools use up to 16 MiB of Torch pinned memory per verification chunk. When using CANN
MegaMoE, select `enable_fused_mc2=2` with the `k31_full_stream` loader and W4A8 MXFP weights.
D2D uses ACL and can overlap the suffix H2D. Each slot has one release event after the last reader.

## Streaming loader

The loader accesses `loading_policy()` during the V2 loading context. If a policy is active,
call `bind_k31_submission(policy, loader_directory)` from `vllm_ascend.expert_rotation.manager`
before reading weights. It obtains the ordered Torch stream handle using the native helper
in `libk31_va0_bound.so`. Build the helper in the loader directory with
`python build_va0_async.py va0_bound` using the installed CANN and torch-npu toolchain.
The helper is shared by all K31 allocators. Pass `bind_copy_threads=True` to
`bind_k31_submission` to dedicate CPU cores to prefetched VA0 copies with combined buffers.

Call `policy.bind_staging()` after communication warm-up and before writing the first shard.
The memfabric allocator preserves each Parameter's identity and reuses its storage after native
conversion. Other allocators leave checkpoint staging unchanged. The GMM and CANN MegaMoE
call sites wait for their slot, consume the original EP order and release it directly.

## Legacy entry point

Existing `expert_rotation_config` selects static placement with
`num_device_experts = local_experts - num_rotating_experts`. Enable only one config.
The compatibility modules in this directory support loaders that still import `install`.
They use the model's loading context and leave the classes and compute functions intact.
Pass `host_allocator`, `memfabric_pool_size_gb` and `wrap_prefetch` directly in
`expert_rotation_config`. The legacy memfabric allocator selects LOCAL with AICPU sparse copies.
Use `expert_offload_config` to select the host allocator and transfer backend independently.
