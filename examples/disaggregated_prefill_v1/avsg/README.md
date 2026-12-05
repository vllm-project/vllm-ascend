# AVSG for disaggregated decode on Ascend

The tested software pair used vLLM Core `c410543d9` and vLLM Ascend `bd6c06fc`. Apply the companion Core patch before installing the two packages. It adds the configuration field, Host-only source group, cache binding and scheduling changes used by this path.

```sh
git -C "$VLLM_CORE" apply --check "$VLLM_ASCEND/examples/disaggregated_prefill_v1/avsg/vllm-core.patch"
git -C "$VLLM_CORE" apply "$VLLM_ASCEND/examples/disaggregated_prefill_v1/avsg/vllm-core.patch"
```

The decode runtime also requires the AVSG Match and Copy operators and a compatible PyTorch bridge. Package the bridge as `vllm_ascend/hisparse/avsg/avsg_pair.so` in the Ascend wheel and make its CANN operator libraries available to the worker. The bridge must register `torch.ops.custom.npu_avsg_match` and `torch.ops.custom.npu_avsg_copy`.

On the decode worker, set `hisparse_config.enable_avsg` in the existing attention configuration. With the paired Core installed, the flag defaults to false and selects native HiSparse. The A2 test used the Ascend HiSparse connector with MemFabric PD transfer, packed INT8 KV and indexer, an 8192-token hot pool and native MTP3.
