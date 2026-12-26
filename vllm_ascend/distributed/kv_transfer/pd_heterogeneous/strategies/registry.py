"""Built-in transfer strategies, loaded only by opted-in V2 workers."""

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.strategies.deepseek_v4 import DeepSeekV4TransferStrategy
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.transfer_contract import CacheTransferStrategy

BUILTIN_TRANSFER_STRATEGIES: tuple[CacheTransferStrategy, ...] = (DeepSeekV4TransferStrategy(),)
