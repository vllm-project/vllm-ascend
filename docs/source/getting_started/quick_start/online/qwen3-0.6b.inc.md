Start the vLLM server in the foreground inside the container. This example uses the default model loading configuration.

<!-- doctest: quickstart-standard-online-serve -->
```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn \
    vllm serve Qwen/Qwen3-0.6B
```

Wait for the server to finish starting. The logs should look like this.

```text
INFO:     Started server process [3594]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Open a second terminal on the same host and query the model list.

<!-- doctest: quickstart-standard-online-model-list -->
```bash
curl --fail http://localhost:8000/v1/models
```

In the second terminal, send a prompt to the model.

<!-- doctest: quickstart-standard-online-completion -->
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

```text
INFO:     Shutting down FastAPI HTTP server.
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
```

When the shell prompt returns, press `Ctrl+D` to exit the container.
