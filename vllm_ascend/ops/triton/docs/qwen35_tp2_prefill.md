# Qwen3.5 TP2 prefill on Ascend 950

For a 32-query-head, two-KV-head model, TP2 assigns 16 queries and one KV head to each rank. The packed path accepts at least 1024 rows. The non-packed path retains the existing K rounding and uses 16-row KV tiles above 16 tokens. A valid run writes contiguous PA_NZ rows. Fragmented slots are checked individually and negative slots are skipped. Both paths mutate the supplied K, V and K-scale caches.

The packed GDN output path is separate. It reads 32 local value heads of width 128 and the strided Z view of a BF16 projection. Each program handles two token rows. It applies RMS normalization in FP32 followed by the SiLU gate and writes the caller-provided output. Short and unsupported inputs fall back to the existing norm. The wrapper checks layout, dtype, gating order, activation and output shape without reading a device scalar. The sequence length is dynamic.

Run the Ascend 950 tests in `test_packed_qfa_prefill.py` and `test_mxfp_k_scale_scatter.py` for packed, fragmented and short cases. End-to-end numerical validation remains pending.
