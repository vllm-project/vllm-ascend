# Configuration Guide

This section provides a detailed configuration guide of vLLM Ascend.

See [NPU Device Selection](device_selection.md) for `--device-ids`, its
interaction with `ASCEND_RT_VISIBLE_DEVICES`, and DP, PD, and Ray examples.

## Parameters ignored on Ascend

vLLM Ascend currently ignores some vLLM parallelism parameters and resets them
during configuration. If you benchmark throughput, check the effective settings
first: a comparison can be misleading when both runs end up with the parameter
disabled.

| Parameter | Requested | Effective on Ascend |
| --- | --- | --- |
| `enable_dbo` | `True` | `False` |
| `ubatch_size` | non-zero (e.g. `2`) | `0` |

When a value is reset, vLLM Ascend logs a warning containing the marker
`parameter=enable_dbo` or `parameter=ubatch_size`, for example:

```
Parameter is currently ignored on Ascend. parameter=enable_dbo, action: resetting to False.
```

Search the startup log for these markers to confirm the effective values before
benchmarking. DBO support itself is tracked separately in #11273.
