# HY4 W4A8 disaggregated serving

Install upstream vLLM at `65ada0c4` and this Ascend branch in the Python environment. Set `HY4_MODEL_PATH` to the W4A8 checkpoint and `HY4_UB_ENDPOINTS` to the local CCU resource directory in each service environment. For a native FP8 checkpoint, set `HY4_QUANTIZATION=` on both services so vLLM reads the checkpoint’s quantization configuration. The Python entry point registers torch-npu before vLLM probes Triton. If an HTTP proxy is configured, include loopback addresses in its bypass list so the local services can reach each other.

```bash
# P: devices 0-3, TP4/DP1 eager.
bash examples/hy4flash/pd_118/start_prefill.sh

# Four separate terminals: D devices 4-7, TP1/PCP1/DP4, DFly5.
bash examples/hy4flash/pd_118/start_decode.sh 0 8200 4 0 127.0.0.1 13445 1 1
bash examples/hy4flash/pd_118/start_decode.sh 1 8201 4 1 127.0.0.1 13445 1 1
bash examples/hy4flash/pd_118/start_decode.sh 2 8202 4 2 127.0.0.1 13445 1 1
bash examples/hy4flash/pd_118/start_decode.sh 3 8203 4 3 127.0.0.1 13445 1 1
```

All four D ranks must start before waiting for distributed initialization.
Each API should return HTTP 200 at `/health`. The proxy is a separate service:
it must route P port 8100 and D ports 8200-8203 before clients use port 19383.
Starting P/D alone does not start that proxy. Check its `/healthcheck` endpoint.

The D example enables DFly draft graphs. Supported batches select the C8 Decode kernels automatically. See the [integration notes](../../../docs/source/developer_guide/hy4_decode_integration.md).
