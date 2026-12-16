# Image version collection

The final build step of the Base and Nightly Dockerfiles runs `collect.py` with
the Dockerfile basename. It prints the component version snapshot to the build
log and saves it inside the image at `/usr/share/vllm-ascend/build-info.json`.

```bash
docker run --rm --entrypoint cat "$IMAGE" /usr/share/vllm-ascend/build-info.json
```

## Maintaining probes

Add each component to `commands.json` with an output `key` and a `fields`
object. Each field maps its name to a command argument array. For example:

```json
{
  "key": "vllm",
  "fields": {
    "version": ["python3", "probes/python_package_version.py", "vllm"],
    "commit_sha": ["sh", "probes/git_commit.sh", "/vllm-workspace/vllm"]
  }
}
```

The collector loads `general` first and then applies matching Dockerfile regex
rules in declaration order. A later rule replaces the entire `fields` object
for the same `key` before any commands run.

Commands run independently from this directory. Put Python and shell helpers in
`probes/` and refer to them by relative path. A successful command's standard
output becomes the field value. Exit status `3` sets that field to `not found`
and other failures set it to `unknown`. An unavailable field leaves other
fields of the same component available.

Snapshot schema version `2` uses these named fields directly under each
component in `components`.
