from vllm.config import VllmConfig
from vllm.model_executor.models import lilicorr as lilicorr_module
from vllm.model_executor.models.lilicorr import LiLiCorr, LiLiCorrForCausalLM

from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer


class AscendLiLiCorr(LiLiCorr):
    """LiLiCorr whose convolutional backbone uses the Ascend DFlash2 layer.

    LiLiCorr.__init__ writes the module-level DFlash2Qwen3DecoderLayer import
    to self.decoder_layer_cls before the backbone is built, so a class-level
    factory cannot override it. Rebinding that module symbol for the whole
    process (the previous patch) also made the upstream LiLiCorr build Ascend
    layers, which vLLM's unit tests reject. Swap the binding only while this
    subclass runs its constructor.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        upstream_decoder_layer = lilicorr_module.DFlash2Qwen3DecoderLayer
        lilicorr_module.DFlash2Qwen3DecoderLayer = DFlash2Qwen3DecoderLayer
        try:
            super().__init__(
                vllm_config=vllm_config,
                start_layer_id=start_layer_id,
                prefix=prefix,
            )
        finally:
            lilicorr_module.DFlash2Qwen3DecoderLayer = upstream_decoder_layer


class AscendLiLiCorrForCausalLM(LiLiCorrForCausalLM):
    model_cls = AscendLiLiCorr
