# SPDX-License-Identifier: Apache-2.0
import ctypes
import os
from contextlib import ExitStack
from math import prod
from pathlib import Path

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, enable_custom_op

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="These integer kernels run on A2/A3",
)


@pytest.fixture(scope="module", autouse=True)
def enable_nz_weights():
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    torch.npu.config.allow_internal_format = True
    try:
        assert enable_custom_op()
        yield
    finally:
        torch.npu.config.allow_internal_format = previous


def pack_int4(values):
    return ((values[..., ::2] & 15) | ((values[..., 1::2] & 15) << 4)).contiguous()


def _custom_op_api():
    libs = (Path(p) / "op_api/lib/libcust_opapi.so" for p in os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":"))
    return ctypes.CDLL(str(next(p for p in libs if p.is_file() and p.parents[2].name == "custom_transformer")))


def test_custom_gmm1_exports():
    # Resolve both entry points on the installed vendor, even if a device skips one kernel variant.
    op = _custom_op_api()
    for name in ("aclnnCustomGroupedMatmulSwigluQuantV2", "aclnnCustomGroupedMatmulSwigluQuantWeightNzV2"):
        assert getattr(op, name + "GetWorkspaceSize")
        assert getattr(op, name)


def _cann17_inputs(m, e, k, n, device="meta"):
    return dict(
        x=torch.empty(m, k, dtype=torch.int8, device=device),
        weight=[torch.empty(e, k, n // 8, dtype=torch.int32, device=device)],
        weight_scale=[torch.empty(e, n, dtype=torch.int64, device=device)],
        weight_assist_matrix=[torch.empty(e, n, dtype=torch.float32, device=device)],
        bias=None,
        x_scale=torch.empty(m, dtype=torch.float32, device=device),
        smooth_scale=None,
        group_list=torch.empty(e, dtype=torch.int64, device=device),
    )


@pytest.mark.parametrize("m", [0, 3])
@pytest.mark.parametrize("e,k,n", [(256, 2048, 1024), (512, 2560, 1280), (256, 2560, 1280)])
def test_cann17_gmm1_meta(m, e, k, n):
    # Qwen4 TP1, Flash-Next TP1 and TP2 with EP. Validate even on empty ranks.
    op = torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz_v2_cann
    inputs = _cann17_inputs(m, e, k, n)
    codes, scales = op(**inputs)
    assert codes.shape == (m, n // 2) and codes.dtype == torch.int8
    assert scales.shape == (m,) and scales.dtype == torch.float32
    assist = inputs["weight_assist_matrix"][0]
    for invalid in (None, [], [assist, assist], [assist.flatten()], [assist.half()], [assist[:-1]], [assist[:, :-1]]):
        inputs["weight_assist_matrix"] = invalid
        with pytest.raises(RuntimeError, match="weight_assist_matrix"):
            op(**inputs)


def test_cann17_gmm1_fake_symbolic_rows():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        m = shape_env.create_unbacked_symint()
        inputs = _cann17_inputs(m, 256, 2560, 1280, device="cpu")
        codes, scales = torch.ops._C_ascend.grouped_matmul_swiglu_quant_weight_nz_v2_cann(**inputs)
        assert codes.shape == (m, 640)
        assert scales.shape == (m,)


def call_acl(x, weight, weight_scale, x_scale, groups, smooth, limit, key, width):
    # Use the operator's native NZ descriptor for INT8 and packed INT4, including the transposed layout.
    acl = ctypes.CDLL("libnnopbase.so")
    op = _custom_op_api()
    ptr, size, integer = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64
    acl.aclCreateTensor.restype = acl.aclCreateTensorList.restype = ptr
    query = op.aclnnCustomGroupedMatmulSwigluQuantV2GetWorkspaceSize
    query.argtypes = (
        [ptr] * 8 + [integer] * 4 + [ptr, ctypes.c_double, ptr, ptr, ctypes.POINTER(size), ctypes.POINTER(ptr)]
    )
    execute = op.aclnnCustomGroupedMatmulSwigluQuantV2
    execute.argtypes = [ptr, size, ptr, ptr]
    acl_int4, acl_int8, acl_float, acl_int64, acl_uint64 = 29, 2, 0, 9, 10
    tokens = x_scale.numel()
    hidden = x.size(1) if key == 3 else 2 * x.size(1)
    codes = torch.empty(tokens, width, dtype=torch.int8, device="npu")
    scales = torch.empty_like(x_scale)

    with ExitStack() as cleanup:

        def descriptor(tensor, dtype, shape=None, storage=None, strides=None, fmt=2, tensor_list=False):
            shape = tuple(tensor.shape) if shape is None else shape
            storage = shape if storage is None else storage
            strides = [prod(shape[i + 1 :]) for i in range(len(shape))] if strides is None else strides
            desc = acl.aclCreateTensor(
                (integer * len(shape))(*shape),
                size(len(shape)),
                dtype,
                (integer * len(shape))(*strides),
                integer(0),
                fmt,
                (integer * len(storage))(*storage),
                size(len(storage)),
                ptr(tensor.data_ptr()),
            )
            assert desc
            if tensor_list:
                # aclDestroyTensorList also releases the tensor descriptors in the list.
                result = acl.aclCreateTensorList((ptr * 1)(desc), size(1))
                assert result
                cleanup.callback(acl.aclDestroyTensorList, ptr(result))
                return result
            cleanup.callback(acl.aclDestroyTensor, ptr(desc))
            return desc

        nz = tuple(weight.shape[:-1]) + ((32 if key == 3 else 64),)
        view = (*nz[:-2], nz[-1], nz[-2]) if key == 5 else nz
        strides = (*[prod(view[i + 1 :]) for i in range(3)], 1, view[-2]) if key == 5 else None
        dtype = acl_int8 if key == 3 else acl_int4
        work_size, executor = size(), ptr()
        status = query(
            descriptor(x, dtype, (tokens, hidden)),
            descriptor(weight, dtype, view, nz, strides, ACL_FORMAT_FRACTAL_NZ, tensor_list=True),
            descriptor(weight_scale, acl_float if key == 3 else acl_uint64, tensor_list=True),
            None,
            None,
            descriptor(x_scale, acl_float),
            descriptor(smooth, acl_float) if smooth is not None else None,
            descriptor(groups, acl_int64),
            0,
            0,
            0,
            1,
            None,
            limit,
            descriptor(codes, acl_int8),
            descriptor(scales, acl_float),
            ctypes.byref(work_size),
            ctypes.byref(executor),
        )
        assert status == 0, f"GetWorkspaceSize returned {status}"
        work = torch.empty(max(work_size.value, 1), dtype=torch.uint8, device="npu")
        assert execute(work.data_ptr(), work_size, executor, torch.npu.current_stream().npu_stream) == 0
        torch.npu.synchronize()
    return codes, scales


_UNSMOOTHED = [(1, 128, 0.0, 0), (19, 256, 0.0, 0), (256, 256, 0.0, 0), (256, 512, 4.0, 0), (513, 1024, 0.0, 0)]
_SMOOTHED = [(17, 256, 4.0, 1), (128, 512, 0.0, 1), (257, 256, 0.0, 2), (511, 512, 4.0, 2)]


@pytest.mark.parametrize(
    "key,tokens,width,limit,smooth_rank",
    [(key, *case) for key in (2, 3, 4, 5) for case in _UNSMOOTHED]
    + [(key, *case) for key in (4, 5) for case in _SMOOTHED],
)
@torch.inference_mode()
def test_per_token_swiglu_quant(tokens, width, limit, smooth_rank, key):
    hidden = 2048
    projection = torch.eye(width, hidden, dtype=torch.int8)
    rows = torch.arange(tokens)
    x = ((rows[:, None] + torch.arange(hidden)) % 5 - 2).to(torch.int8)
    # Move the peak between channels so a previous row or workspace value gives a different scale.
    x[rows, (rows * 73 + 11) % width] = (rows % 5 + 3).to(torch.int8)
    x_scale = torch.tensor([0.5, 1.0, 2.0])[rows % 3]
    smooth = None
    if smooth_rank == 1:
        smooth = torch.tensor([2.0])
    elif smooth_rank == 2:
        smooth = torch.tensor([0.5, 1.0, 2.0, 1.0]).repeat(width // 4).unsqueeze(0)

    weight_scale = torch.ones(1, 2 * width)
    if key != 3:
        weight_scale = weight_scale.view(torch.int32).long()
    if key == 2:
        # Interleave empty experts with active experts and give each a distinct projection.
        expert_ids = torch.tensor([0, 1, 3, 4, 6, 7])[rows % 6].sort().values
        groups = expert_ids.bincount(minlength=8).npu()
        columns = (torch.arange(width) + 13 * torch.arange(8)[:, None]) % width
        matrix = projection[columns].repeat(1, 2, 1).transpose(1, 2)
        projected = x.gather(1, columns[expert_ids])
        weight = torch_npu.npu_format_cast(pack_int4(matrix).npu(), ACL_FORMAT_FRACTAL_NZ)
        # MSD subtracts 8 from the low nibble. A unit projection needs a correction of 8.
        codes, scales = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
            x=x.npu(),
            weight=[weight.view(torch.int32)],
            weight_scale=[weight_scale.repeat(8, 1).npu()],
            x_scale=x_scale.npu(),
            group_list=groups,
            group_list_type=1,
            weight_assist_matrix=[torch.full((8, 2 * width), 8.0, device="npu")],
            swiglu_limit=limit,
        )
    else:
        groups = torch.tensor([tokens], device="npu")
        projected = x[:, :width]
        projection = projection.repeat(2, 1)
        matrix = projection if key == 5 else projection.T
        k, n = matrix.shape
        block = 32 if key == 3 else 64
        nz = matrix.reshape(k // 16, 16, n // block, block).permute(2, 0, 1, 3).contiguous().unsqueeze(0)
        weight = nz if key == 3 else pack_int4(nz)
        codes, scales = call_acl(
            (x if key == 3 else pack_int4(x)).npu(),
            weight.npu(),
            weight_scale.npu(),
            x_scale.npu(),
            groups,
            smooth.npu() if smooth is not None else None,
            limit,
            key,
            width,
        )
    projected = projected.float() * x_scale[:, None]
    gate = projected.clamp(max=limit) if limit else projected
    up = projected.clamp(-limit, limit) if limit else projected
    expected = torch.nn.functional.silu(gate) * up
    if smooth is not None:
        expected *= smooth
    expected_scales = expected.abs().amax(dim=1) / 127
    expected_codes = (expected / expected_scales[:, None]).round().to(torch.int8)
    torch.testing.assert_close(scales.cpu(), expected_scales, rtol=0.001, atol=1e-6)
    torch.testing.assert_close(codes.cpu(), expected_codes, rtol=0, atol=0)
