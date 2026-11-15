[root@controller vllm-ascend-vq2a8]# python tools/tests/run_vq2a8_accuracy_suite.py \
  --runtime-record "$SERVE_DIR/service-runtime.json" \
  --base-url http://127.0.0.1:8003 \
  --model vq2a8 \
  --datasets gpqa  \
  --offline-data-dir /mnt/share/g00872988/vq2a8-eval-data \
  --no-thinking \
  --temperature 1 --top-p 1 --seed 0 --repeats 8 \
  --concurrency 64 \
  --max-tokens 131072 --timeout 7200 \
  --label noperm-mixed-nonrouted-fp8-native-full-ffn-mrv2-tp4-dp1-ep4-b64-c64-no-thinking-t1-r20-o131072 \
  --result-dir benchmark-results/accuracy
2026-11-15 22:32:57 - evalscope - INFO: No model is provided, using DummyCustomModel for testing.
Processing records: 100%|████████████████████████████████████████████████████████████| 198/198 [00:00<00:00, 63789.25it/s]
EvalScope accuracy failed: [Errno 2] No such file or directory: '/service-runtime.json'
[root@controller vllm-ascend-vq2a8]# 