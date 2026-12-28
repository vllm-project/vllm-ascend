# Qwen4 BF16 small-row HyperConnection path

Opt in with `--additional-config '{"enable_qwen4_hc_small_rows": true}'`.
This ports the project's HC80 small-row arithmetic into the existing upstream
HyperConnection lifecycle, without model monkeypatches or fixed layer-count
assumptions. HC80 refers to the 80 attention/MLP HC sites in the measured model;
this implementation does not require that model depth.

For BF16 HC4, width 8192 and low rank 256, prepare a derived 288-row NZ down
projection, including the original gate rows. In the existing graph-only
small-row decomposed path, load four HC streams together and preserve their
left-to-right FP32 accumulation. Residual combine/norm, down projection and
activation reuse upstream operators. Other dtypes, widths, row counts or HC
structures retain the prior implementation. This is not one kernel for every
HC operation. Original checkpoint parameters are unchanged; derived NZ buffers
use the existing reload-address preservation mechanism.

The historical model used HC80 as part of a successful optimization stack,
but has no isolated complete-100-request end-to-end gain for HC80 alone.
This current-main port is a draft: validate BF16 numerical equivalence,
partial residual padding, checkpoint reload, fake/compile/ACLGraph and actual
TTFT/TPOT/accuracy before enabling broadly. Existing CANN TextGatedResidual
registration and supported NZ preparation remain prerequisites.
