# PIVOT Reuse on Ascend 950

Enable with `--additional-config '{"enable_pivot_lightning_indexer":true}'`.
The default is disabled. Use the BF16 indexer with 32 query heads, head dimension
128, paged keys and Top-2048. C4 and C8 indexer caches are unsupported.

[PIVOT](https://arxiv.org/abs/2607.24593) shares a prefix scan across up to
four consecutive queries. The kernel averages query rows and weights per group,
then restores newly visible causal keys for each row. Short prefixes and
ungrouped inputs use the underlying per-row path. This is approximate selection.
BF16 rounding can change ties near the cutoff. Validate task quality on the
intended workload before enabling it.
