"""Use the packaged TextGR operator or compile it into the PyTorch extension cache."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def build():
    import torch_npu  # noqa: F401
    from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import text_gated_residual_op_builder
    from torch.utils.cpp_extension import load

    cfg = text_gated_residual_op_builder
    cfg.ensure_initialized()
    return load(
        name="_vllm_ascend_textgr_chunks",
        sources=[str(Path(__file__).with_name("textgr_chunks.cpp"))],
        extra_include_paths=cfg.get_absolute_paths(cfg.include_paths()),
        extra_cflags=cfg.cxx_args(),
        extra_ldflags=cfg.extra_ldflags(),
        verbose=True,
    )


if __name__ == "__main__":
    import shutil

    shutil.copy2(build().__file__, Path(__file__).with_name("_vllm_ascend_textgr_chunks.so"))
else:
    from importlib.util import find_spec

    if find_spec(f"{__package__}._vllm_ascend_textgr_chunks") is not None:
        from ._vllm_ascend_textgr_chunks import forward
    else:
        forward = build().forward
