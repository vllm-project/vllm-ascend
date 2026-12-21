"""Built-in transfer strategies, loaded only by opted-in V2 workers."""

from ..transfer_layout import ModelTransferStrategy
from .deepseek_v4_transfer import DeepSeekV4TransferStrategy

MODEL_TRANSFER_STRATEGIES: tuple[ModelTransferStrategy, ...] = (DeepSeekV4TransferStrategy(),)
