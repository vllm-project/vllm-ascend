# Image version collection

The final build step of the Base and Nightly Dockerfiles runs `collect.py` with
the Dockerfile basename. It prints the component version snapshot to the build
log and saves it inside the image at `/usr/share/vllm-ascend/build-info.json`.

```bash
docker run --rm --entrypoint cat "$IMAGE" /usr/share/vllm-ascend/build-info.json
```

## Maintaining probes

Add each probe to `commands.json` with an output `key` and a command `argv`.
The collector loads `general` first and then merges matching Dockerfile regex
rules in declaration order. A later rule replaces an earlier probe with the
same `key` before any commands run.

Each `argv` is a standalone command executed from this directory. Put Python
and Shell helper scripts in `probes/` and refer to them by relative path.
Commands print the value to standard output on success. Exit status `3` reports
`not found` for a missing component or version. Other failures report `unknown`.
