# GLM-5.3 A5 Decode startup on v0.34

On `v0.34.0rc1-a5`, GLM-5.3 FP4 disaggregated Decode with expert parallelism
can fail during initialization when automatic MoE communication selects MC2:

```text
aclnnMoeDistributeDispatchV4 failed, error code is 507899
```

The affected build also rejects the legacy `moe_comm_method` field in
`--additional-config`. If your build supports an explicit MoE communication
setting, use that setting to select AllGather instead of this workaround.

## Apply to the Decode launch

Remove the unsupported field. Inside the Decode container, make this directory
available and prepend it to `PYTHONPATH` for the Decode command. In this example,
run from the checkout root and use your existing model path and Decode arguments:

```bash
compat_dir="$PWD/examples/disaggregated_prefill_v1/glm53_a5_v034_startup"
PYTHONPATH="$compat_dir${PYTHONPATH:+:$PYTHONPATH}" \
  vllm serve "$MODEL_PATH" "${decode_args[@]}"
```

Python loads `sitecustomize.py` in the launcher and in fresh Python interpreters
that inherit the path. It replaces only the active hardware profile's MoE
communication policy for that process. Check stderr for `[glm53-compat]` and
`->ALLGATHER`, then check Decode health and send one request through the PD
proxy. If your deployment already uses `sitecustomize.py`, this example may
shadow it; check for an existing hook before adding the path.

Use this only for the affected v0.34 A5 deployment without LoRA or expert
parallel load balancing (EPLB). The example relies on an internal profile field
and does not repair the underlying MC2 error. To revert it, remove the directory
from the Decode command's `PYTHONPATH` and restart Decode.

If Decode advances through static kernel compilation but the API worker hits
its engine readiness deadline, adjust the existing
`VLLM_ENGINE_READY_TIMEOUT_S` and the deployment health deadline separately.
For the affected deployment, a 3,600-second budget allowed compilation to finish.
