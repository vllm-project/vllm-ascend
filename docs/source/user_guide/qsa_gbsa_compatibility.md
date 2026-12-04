# QSA GBSA head-width compatibility

The installed GBSA metadata kernel may support fewer head widths than the model.
For installations limited to 128-dimensional GBSA heads, set
`VLLM_ASCEND_QSA_GBSA_NATIVE_HEAD_DIM=128` before worker initialization.

The default is `0`, which retains native GBSA behavior. Supported values are `0`
and `128`; this variable contains no credentials. It describes the installed
kernel capability and should not be inferred solely from A2/A3 hardware.

With the limit set, 128-D heads keep the existing GBSA path. They still require
support for the QSA sparse block shape `[1, 4]` in the installed operator.
Other head widths use paged FIA with the same selected groups, causal visibility,
and residual tokens. KV pages remain descriptor-backed views. The compatibility
path tiles query rows within the FIA workspace row and mask limits.

FULL graph support is disabled for affected head widths because the fallback
reads live device lengths on the host. Use eager or PIECEWISE execution.

Validate accuracy, latency and temporary memory on the actual installed
CANN/operator version before enabling this fallback in production.
