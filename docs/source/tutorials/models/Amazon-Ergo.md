# Amazon Ergo

[Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) is a text model with sliding-window and global attention. This guide covers the MXFP4 checkpoint on a single node with eight Ascend 950DT devices. The configured input and output limit is 524,288 tokens.

## Environment preparation

Follow the [950DT installation instructions](../../getting_started/installation.md#installation-ascend-docker-runtime) and use an openEuler container with CANN 9.3, vLLM 0.34.0, and a vLLM Ascend revision that includes Ergo support. Allocate eight devices and mount the Hugging Face cache if the weights are already downloaded. The serving instance loads both the target checkpoint and the [Ergo DSpark draft](https://huggingface.co/Amazon-FMR/Ergo-dspark).

## Deployment

Run the following command inside the Ascend image:

```bash
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_ALGO=level0:fullmesh
export HCCL_BUFFSIZE=128
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

vllm serve Amazon-FMR/Ergo \
    --revision 368c86648a928e769539f3f720a42aa85450d1eb \
    --served-model-name ergo-mxfp4 \
    --tensor-parallel-size 8 \
    --distributed-executor-backend mp \
    --dtype bfloat16 \
    --max-model-len 524288 \
    --max-num-seqs 4 \
    --max-num-batched-tokens 2048 \
    --gpu-memory-utilization 0.95 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --reasoning-parser ergo \
    --enable-auto-tool-choice \
    --tool-call-parser ergo \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[9,18,27,36],"max_cudagraph_capture_size":36}' \
    --speculative-config '{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","revision":"dd6ea892381880c614a3b6167efb37ebd6dc781f","num_speculative_tokens":8,"draft_tensor_parallel_size":8,"max_model_len":524288,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'
```

## Expert parallel

For EP8, append `--enable-expert-parallel` to the TP8 command. Attention and
the draft continue to use TP8 while the target's experts are sharded across
all eight devices. This recipe uses one data-parallel replica on a single node.

With CANN 9.3.0.P257 and its `cann_ops_transformer` package, the configuration
above uses MC2 for the single-request EP8 decode graph with fixed DSpark K=8.
The 0.95 memory budget was validated at the 524,288-token limit. A run with a
0.92 budget had insufficient KV cache capacity for that limit. Larger decode
graphs use fixed-size HCCL all-to-all, and larger prefill batches use
variable-size all-to-all.

## Functional verification

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"ergo-mxfp4","messages":[{"role":"user","content":"What is 17 times 19?"}],"reasoning_effort":"high","max_tokens":256}'
```

The API accepts `reasoning_effort: "high"` to enable Ergo's reasoning mode. For tool use, pass an OpenAI-compatible `tools` list and `tool_choice: "auto"`. When the model calls a tool, send its result back in a `tool` message with the corresponding `tool_call_id`.

## Performance validation

For the 512K boundary check, send a cold request with 524,287 input tokens and one output token. Test a request above the combined limit. With streaming enabled, record time to first token and decode throughput for each workload after warming up the graph buckets. Include tool and reasoning checks as separate requests.
