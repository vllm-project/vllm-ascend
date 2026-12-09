# AVSG for disaggregated decode on Ascend

Apply the companion patch to vLLM Core `c410543d9` before installing Core and this version of vLLM Ascend. With AVSG enabled, Core keeps the native HiSparse Hot cache group, omits the Resident group, and binds each layer to its assigned Hot pages and the received Host KV. The scheduler assigns Hot pages to cold and resumed decode requests.

```sh
git -C "$VLLM_CORE" apply --check "$VLLM_ASCEND/examples/disaggregated_prefill_v1/avsg/vllm-core.patch"
git -C "$VLLM_CORE" apply "$VLLM_ASCEND/examples/disaggregated_prefill_v1/avsg/vllm-core.patch"
```

Install the AVSG Match and Copy operators for the target device. Package the matching PyTorch bridge as `vllm_ascend/hisparse/avsg/avsg_pair.so` in the Ascend wheel and make its CANN operator libraries available to the decode worker. The bridge must register `torch.ops.custom.npu_avsg_match` and `torch.ops.custom.npu_avsg_copy`.

For packed INT8 decode, Match supplies the Copy mapping and the request-local Hot slots. Paged C8 sparse attention reads those slots through the native Hot block table. Each layer needs contiguous Hot pages. The compact Core layout supports uniform C8 indexer pages and a mix of C8 and BF16 indexer layers. BF16 layers use a separate dense segment in the same allocation. Layers sharing an indexer reuse the same Plan and ordered slots.

On the decode worker, set `hisparse_config.enable_avsg` in the existing attention configuration. With the paired Core installed, the flag defaults to false and selects native HiSparse. The A2 test used the Ascend HiSparse connector with MemFabric PD transfer, packed INT8 KV and indexer, an 8192-token hot pool and native MTP3.
