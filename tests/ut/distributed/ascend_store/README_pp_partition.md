# Nonuniform PP cache ownership tests

See [the user guide](../../../../docs/source/developer_guide/nonuniform_pp.md)
for configuration, namespace migration and validation scope.

`test_pp_partition.py` covers actual descriptor ownership, sparse groups,
partial blocks, lookup expansion and draft tails. The model cache-layout
regression is `tests/ut/models/test_qwen4_exp_pp_cache_layout.py`.
