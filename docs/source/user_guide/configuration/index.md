# Configuration Guide

This section provides a detailed configuration guide of vLLM Ascend.

See [NPU Device Selection](device_selection.md) for `--device-ids`, its
interaction with `ASCEND_RT_VISIBLE_DEVICES`, and DP, PD, and Ray examples.

## Check whether dual batch overlap is active

The Ascend platform resets `enable_dbo=True` to `False` and a nonzero
`ubatch_size` to `0` during configuration normalization. This applies even
when the data parallel size is greater than one. The server can still start,
so successful startup does not mean that dual batch overlap (DBO) is active.

Before comparing throughput with and without DBO, check the worker startup
logs for `parameter=enable_dbo` and `parameter=ubatch_size` reset warnings.
If you see these warnings, remove the corresponding options from the launch
command. Do not attribute a timing difference between the two runs to DBO.
