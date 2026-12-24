"""Built-in transfer strategies, loaded only by opted-in V2 workers."""

from ..transfer_contract import CacheTransferStrategy
from .deepseek_v4 import DeepSeekV4TransferStrategy

BUILTIN_TRANSFER_STRATEGIES: tuple[CacheTransferStrategy, ...] = (DeepSeekV4TransferStrategy(),)
