The following Qwen3-0.6B example has been validated on Atlas 300I Duo and Atlas 200I Pro.

???+ important "Runtime requirements for this hardware path"

    - Use `float16`.
    - Use `FULL_DECODE_ONLY` and limit the graph capture sizes.
    - `enable_npugraph_ex` is not supported. Set `--additional-config '{"ascend_compilation_config": {"enable_npugraph_ex":false}}'`.

Start the vLLM server in the foreground inside the container.

<!-- doctest: quickstart-300i-duo-online-serve -->

```bash
# Start the vLLM online server for Qwen3-0.6B with float16 and FULL_DECODE_ONLY graph mode
# --max-num-seqs 8 caps concurrent sequences to fit device memory; cudagraph_capture_sizes limits the captured graph sizes to [1,2,4,8]
# --additional-config disables enable_npugraph_ex, which is unsupported on this hardware path
vllm serve Qwen/Qwen3-0.6B \
    --dtype float16 \
    --max-num-seqs 8 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
    --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}'
```

Wait for the server to finish starting. The logs should look like this.

```output
INFO:     Started server process [3594]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Open a second terminal on the same host and query the model list.

<!-- doctest: quickstart-300i-duo-online-model-list -->

```bash
curl --fail http://localhost:8000/v1/models
```

In the second terminal, send a prompt to the model.

<!-- doctest: quickstart-300i-duo-online-completion -->

```bash
curl --fail http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3-0.6B",
        "prompt": "Beijing is a",
        "max_tokens": 5,
        "temperature": 0
    }'
```

Confirm that the response contains nonempty generated text in `choices[0].text`.
An error response or an empty completion does not confirm successful inference.

To stop the server, return to the first terminal and press `Ctrl+C`.

```output
INFO:     Shutting down FastAPI HTTP server.
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
```

When the shell prompt returns, press `Ctrl+D` to exit the container.
