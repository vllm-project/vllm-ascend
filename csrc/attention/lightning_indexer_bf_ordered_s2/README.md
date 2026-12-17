# Ordered BF16 LightningIndexer on Ascend 950

This variant uses CANN [LightningIndexerV2](https://gitcode.com/cann/ops-transformer/tree/462dcdcbb7595377d8e365eca16c0d6fa3c395d0/attention/lightning_indexer_v2).
CMake runs `ordered/prepare.py` before operator discovery. An uncached build uses Git with sparse checkout.
For offline builds, run `python3 ordered/prepare.py` once in this directory on a connected
machine. Copy `lightning_indexer_v2-462dcdcbb759.zip` from `csrc/third_party/pkg/` to the
same path on the build machine, or to the configured `CANN_3RD_LIB_PATH/pkg/` directory.
The preparation step requires Python 3.10+ and GNU patch. It verifies all 47 source files before use.

Edit the tracked headers and `ordered/ordered.patch`. The two generated directories
`op_host/` and `op_kernel/` are overwritten on configuration.
The patch keeps logical token order, marks ties at the native cutoff before BF16 rounding,
and pads short causal rows with -1. The resolver reads the cutoff flag from bit 30.
When updating CANN, review the source digest and the patch together and rerun the decode tests.
