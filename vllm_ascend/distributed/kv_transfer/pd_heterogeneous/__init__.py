"""Heterogeneous PD KV conversion: converters, staging and page mapping."""

# Importing the model converters registers them in the converter registry.
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous import dsa_convert  # noqa: F401
