## 精度测试

```bash
cd /home/xxz/ops-transformer-master/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/examples/arch35/mixed_w2_w4_test
bash build.sh                          # 编译精度 harness (test_mixed_w2_w4_dynamic)
/home/Anaconda3/envs/xxz/bin/python3 run_precision.py --config precision_cases.json
```

- `precision_cases.json`: 12 个 case（4 decode + 8 prefill），每个 case 带 swiglu_variant（0/1/2）
- 全 W2: `gate_up_w4` 和 `down_w4` 全 0
- 全 W4: `gate_up_w4` 和 `down_w4` 全 1（用 make_w4_cases.py 转换）
- 精度标准: rtol=0.01, atol=0.01, match ≥ 99.9%
- 输出: precision_runs/<timestamp>/summary.json + 每个 case 的 precision_report.json

## 性能测试（msprof，防 L2 命中）

```bash
cd /home/xxz/ops-transformer-master/gmm/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz/examples/arch35/mixed_w2_w4_test
bash build_perf.sh                     # 编译性能 harness (test_mixed_w2_w4_perf)
/home/Anaconda3/envs/xxz/bin/python3 run_perf_msprof.py --config precision_cases.json --warmup 10 --test-iters 100
```
