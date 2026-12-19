# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""BF16 HC residual update for Ascend A3 and triton-ascend 3.6.0.post3."""

import hashlib
import tempfile
from importlib import import_module
from pathlib import Path

from vllm.triton_utils import tl, triton

tla = tl.extra.tla


# A3 uses UB vector instructions. The TLA SIMD API emits register operations
# for a different architecture. Bind only the three missing UB primitives
# as private functions in this kernel's TLA module, inlined before lowering.
def _vector_intrinsics() -> str:
    def ub(n, dtype, *, view=False):
        layout = "strided<[1], offset: ?>, " if view else ""
        return f"memref<{n}x{dtype}, {layout}#hivm.address_space<ub>>"

    def cast(name, src, dst):
        return f"""
        tt.func private @{name}(%x: {src}, %y: {dst}) {{
            hivm.hir.vcast ins(%x : {src}) outs(%y : {dst})
            tt.return
        }}
        """

    block = ub(2048, "f32")
    stream = ub(2048, "f32", view=True)
    code = cast("weights_f32", ub(4, "bf16", view=True), ub(4, "f32", view=True))
    code += cast("block_f32", ub(2048, "bf16"), block)
    code += cast("row_f32", ub(8192, "bf16"), ub(8192, "f32"))
    code += cast("row_bf16", ub(8192, "f32"), ub(8192, "bf16"))
    code += f"""
    tt.func private @scale_block(%x: {block}, %s: f32, %y: {block}) {{
        hivm.hir.vmul ins(%x, %s : {block}, f32) outs(%y : {block})
        tt.return
    }}
    tt.func private @add_stream(%x: {stream}, %y: {block}) {{
        hivm.hir.vadd ins(%x, %y : {stream}, {block}) outs(%x : {stream})
        tt.return
    }}
    """
    return "module {\n" + code + "}\n"


class _A3Source(tla._TLAJITFunction.ASTSource):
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
            _vector("add_stream", (stream, product))
        # Round before the following HC layer reads the updated residual.
        _vector("row_bf16", (acc, output))
        tla.store_ub_to_gm(output, tla.view(output_ptr, (8192,), offsets=(row * 8192,)))


_hc_combine_tla_kernel.ASTSource = _A3Source
