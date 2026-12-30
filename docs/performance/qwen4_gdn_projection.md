# Packed BF16 GDN input projection

Opt in with `--additional-config '{"enable_fused_gdn_projection": true}'`.
The default remains the upstream two-projection path. This combines already
loaded local QKVZ and BA column shards; it does not change checkpoint loading
or TP slicing. Derived weights are nonpersistent and original parameters remain
available for reload. Prepare weights before capture. Refresh keeps the existing
buffer address for a compatible reload.

Scope: unquantized BF16, bias-free local noninterleaved packed GDN. Quantized,
interleaved, gathered-output and incompatible shard layouts are rejected when
explicitly requested. LoRA, quantized configuration, PCP and DCP beyond one are explicitly rejected.
Sleep/wake and online weight-update lifecycle qualification remains outstanding. Returning two
views changes the output stride and must be checked at downstream consumers.
This uses an additional concatenated weight buffer.

Historical project evidence covers the combined optimized model. There is no
isolated full-model gain attributable only to concatenating these projections.
This port onto current main has not been device-qualified. Required validation:
TP1/2/4 local shard equivalence, both views and strides, reload, eager/compile/
ACLGraph, and fixed-workload TTFT/TPOT plus model accuracy.
