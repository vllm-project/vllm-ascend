# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""BF16 HC residual update for Ascend A3 and triton-ascend 3.6.0.post3."""

import hashlib
import tempfile
from importlib import import_module
from pathlib import Path

from vllm.triton_utils import tl, triton

tla = tl.extra.tla


def _ub(n, dtype="f32", view=False):
    layout = "strided<[1], offset: ?>, " if view else ""
    return f"memref<{n}x{dtype}, {layout}#hivm.address_space<ub>>"


def _op(name, instruction, dst, *inputs, factor=None):
    """Declare a private A3 UB operation. Its exact signature participates in the JIT key."""
    types = list(inputs)
    args = [f"%x{i}" for i in range(len(types))]
    params = ", ".join(f"{v}: {t}" for v, t in zip(args, types))
    extra = ""
    if factor is not None:
        extra = f"%f = arith.constant {factor:.10e} : f32"
        args.append("%f")
        types.append("f32")
    return f"""
    tt.func private @{name}({params}, %y: {dst}) {{
        {extra}
        hivm.hir.{instruction} ins({", ".join(args)} : {", ".join(types)}) outs(%y : {dst})
        tt.return
    }}
    """


# The A3 backend needs UB instructions in place of register SIMD. Both HC
# kernels bind private functions that are inlined before lowering.
def _vector_intrinsics() -> str:
    block = _ub(2048)
    stream = _ub(2048, view=True)
    ops = [
        _op("weights_f32", "vcast", _ub(4, view=True), _ub(4, "bf16", view=True)),
        _op("block_f32", "vcast", block, _ub(2048, "bf16")),
        _op("row_f32", "vcast", _ub(8192), _ub(8192, "bf16")),
        _op("row_bf16", "vcast", _ub(8192, "bf16"), _ub(8192)),
        _op("scale_block", "vmul", block, block, "f32"),
        _op("add_stream", "vadd", stream, stream, block),
    ]
    return "module {\n" + "".join(ops) + "}\n"


class _A3Source(tl.extra.tla._TLAJITFunction.ASTSource):
    """Include the kernel's private A3 instructions in the JIT cache key."""

    intrinsics = staticmethod(_vector_intrinsics)

    def hash(self):
        return hashlib.sha256((super().hash() + self.intrinsics()).encode()).hexdigest()

    def make_ir(self, target, options, codegen_fns, module_map, context):
        # The pinned parser takes a filename. No on-disk extension or global compiler hook.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hc_vectors.mlir"
            path.write_text(self.intrinsics(), encoding="utf-8")
            module = triton._C.libtriton.ir.parse_mlir_module(str(path), context)
        constexprs = {self.fn.arg_names[i[0]]: value for i, value in self.constants.items()}
        # Match TLA's lazy compiler loading, using the backend chosen by vLLM.
        compiler = import_module(".compiler", tla.__name__)
        return compiler.ast_to_ttir(
            self.fn, self.signature, constexprs, context=context, options=options, module=module, attrs=self.attrs
        )


@tl.core.builtin
def _vector(name, args, _semantic=None, _generator=None):
    symbol = _generator.module.get_function(tl.core._unwrap_if_constexpr(name))
    _semantic.builder.call(symbol, [arg.handle for arg in args])


@tla.jit
def _hc_combine_tla_kernel(residual_ptr, block_ptr, injection_ptr, output_ptr):
    row = tla.program_id(0)
    with tla.scope.vector():
        residual = tla.alloc((8192,), tl.bfloat16)
        block = tla.alloc((2048,), tl.bfloat16)
        output = tla.alloc((8192,), tl.bfloat16)
        acc = tla.alloc((8192,), tl.float32)
        block_fp32 = tla.alloc((2048,), tl.float32)
        product = tla.alloc((2048,), tl.float32)
        # Reserve a whole 32-byte UB block but read exactly four BF16 elements.
        weights = tla.subview(tla.alloc((16,), tl.bfloat16), (0,), (4,))
        scales = tla.alloc((8,), tl.float32)
        tla.load_gm_to_ub(tla.view(injection_ptr, (4,), offsets=(row * 4,)), weights)
        tla.load_gm_to_ub(tla.view(block_ptr, (2048,), offsets=(row * 2048,)), block)
        tla.load_gm_to_ub(tla.view(residual_ptr, (8192,), offsets=(row * 8192,)), residual)
        _vector("weights_f32", (weights, tla.subview(scales, (0,), (4,))))
        _vector("block_f32", (block, block_fp32))
        _vector("row_f32", (residual, acc))
        for c in tla.static_range(4):
            alpha = tla.load_scalar(tla.subview(scales, (c,), (1,)))
            stream = tla.subview(acc, (c * 2048,), (2048,))
            _vector("scale_block", (block_fp32, alpha, product))
            _vector("add_stream", (stream, product, stream))
        # Round before the following HC layer reads the updated residual.
        _vector("row_bf16", (acc, output))
        tla.store_ub_to_gm(output, tla.view(output_ptr, (8192,), offsets=(row * 8192,)))


_hc_combine_tla_kernel.ASTSource = _A3Source
