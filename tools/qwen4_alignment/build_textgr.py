"""Build the TextGatedResidual extension with the installed CANN headers and ABI."""

import os
import sys
from pathlib import Path

import torch_npu
from torch.utils.cpp_extension import load
from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
    text_gated_residual_op_builder,
)


def build(root):
    cfg = text_gated_residual_op_builder
    cfg.ensure_initialized()
    target = root
    target.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MAX_JOBS", "1")
    module = load(
        name="q4_textgr_chunks",
        sources=[str(Path(__file__).with_name("q4_textgr_chunks.cpp"))],
        extra_include_paths=cfg.get_absolute_paths(cfg.include_paths()),
        extra_cflags=cfg.cxx_args(),
        extra_ldflags=cfg.extra_ldflags(),
        build_directory=str(target),
        verbose=True,
    )
    print(module.__file__, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
