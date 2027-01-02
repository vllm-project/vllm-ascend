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


def call_acl(x, weight, weight_scale, x_scale, groups, smooth, limit, key, width):
    # Use the operator's native NZ descriptor for INT8 and packed INT4, including the transposed layout.
    acl = ctypes.CDLL("libnnopbase.so")
    libs = (Path(p) / "op_api/lib/libcust_opapi.so" for p in os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":"))
    op = ctypes.CDLL(str(next(p for p in libs if p.is_file() and p.parents[2].name == "custom_transformer")))
    ptr, size, integer = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64
    acl.aclCreateTensor.restype = acl.aclCreateTensorList.restype = ptr
    query = op.aclnnGroupedMatmulSwigluQuantV2GetWorkspaceSize
    query.argtypes = (
        [ptr] * 8 + [integer] * 4 + [ptr, ctypes.c_double, ptr, ptr, ctypes.POINTER(size), ctypes.POINTER(ptr)]
    )
    execute = op.aclnnGroupedMatmulSwigluQuantV2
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


@pytest.mark.parametrize(
    "hidden,width,group_list_type,counts",
    [
        # PreNZ (key 6): 4 workspace splits, expert spanning split, consecutive/trailing empty experts, 1x64 tail tile.
        (576, 512, 1, (7, 0, 0, 8, 7169, 7160, 7177, 0)),
        # PreNZ (key 6): 2 workspace splits, cumulative group_list_type=0, tight A8W4 UB row boundary (N=128).
        (576, 64, 0, (7, 0, 0, 8, 30825, 9, 0, 0)),
        # ND fallback (key 2): K not divisible by 64, projecting tail columns to guard against 32B copy truncation.
        (544, 256, 1, (7, 0, 0, 8, 1, 1, 0, 0)),
    ],
)
@torch.inference_mode()
def test_a8w4_msd_prenz_and_fallback(hidden, width, group_list_type, counts):
    groups = torch.tensor(counts, dtype=torch.int64)
    tokens = int(groups.sum())
    expert_ids = torch.arange(len(counts)).repeat_interleave(groups)
    group_list = groups if group_list_type == 1 else groups.cumsum(0)

    rows = torch.arange(tokens)
    x = ((rows[:, None] + torch.arange(hidden)) % 5 - 2).to(torch.int8)
    # Place per-row peaks inside the projected tail columns so copy truncation or row/expert skew changes scales.
    tail_start = hidden - width
    x[rows, tail_start + (rows * 73 + 11) % width] = (rows % 5 + 3).to(torch.int8)
    x_scale = torch.tensor([0.5, 1.0, 2.0])[rows % 3]

    columns = tail_start + (torch.arange(width) + 13 * torch.arange(len(counts))[:, None]) % width
    factor = torch.arange(1, len(counts) + 1, dtype=torch.int8) % 7 + 1
    matrix = torch.eye(hidden, dtype=torch.int8)[columns].repeat(1, 2, 1).transpose(1, 2) * factor[:, None, None]
    weight = torch_npu.npu_format_cast(pack_int4(matrix).npu(), ACL_FORMAT_FRACTAL_NZ)
    weight_scale = torch.ones(len(counts), 2 * width).view(torch.int32).long()
    assist = (8 * factor.float())[:, None].repeat(1, 2 * width)

    codes, scales = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(
        x=x.npu(),
        weight=[weight.view(torch.int32)],
        weight_scale=[weight_scale.npu()],
        x_scale=x_scale.npu(),
        group_list=group_list.npu(),
        group_list_type=group_list_type,
        weight_assist_matrix=[assist.npu()],
    )

    projected = x.gather(1, columns[expert_ids]).float() * factor[expert_ids, None] * x_scale[:, None]
    expected = torch.nn.functional.silu(projected) * projected
    expected_scales = expected.abs().amax(dim=1) / 127
    expected_codes = (expected / expected_scales[:, None]).round().to(torch.int8)
    torch.testing.assert_close(scales.cpu(), expected_scales, rtol=0.001, atol=1e-6)
    torch.testing.assert_close(codes.cpu(), expected_codes, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("experts", "m", "width", "gl_type", "modes", "use_graph"),
    [
        (16, 16, 256, 1, ("spread", "single"), False),
        (16, 17, 160, 1, ("spread",), False),
        (16, 65, 160, 1, ("spread",), False),
        (16, 32, 256, 0, ("sparse", "zero"), False),
        (16, 64, 256, 1, ("padded",), False),
        (16, 0, 256, 1, ("zero",), False),
        # K=512, N=4096 => PreNZ mLimit=1984 (single-pass vs multi-pass boundary).
        (4, 1984, 2048, 1, ("spread",), False),
        (4, 1985, 2048, 0, ("spread",), False),
        (4, 1985, 2048, 1, ("spread",), False),
        (16, 64, 256, 1, ("spread", "single", "padded", "zero", "spread"), True),
        (16, 64, 256, 0, ("spread", "padded", "zero"), True),
    ],
)
@torch.inference_mode()
def test_grouped_matmul_swiglu_quant_v2_a8w4_small_m(experts, m, width, gl_type, modes, use_graph):
    hidden, rows = 512, torch.arange(m)
    x = ((rows[:, None] + torch.arange(hidden)) % 5 - 2).to(torch.int8)
    if m > 0:
        x[rows, (rows * 73 + 11) % min(width, hidden)] = (rows % 5 + 3).to(torch.int8)
    x_scale = torch.tensor([0.5, 1.0, 2.0])[rows % 3]
    cols = (torch.arange(width) + 13 * torch.arange(experts)[:, None]) % hidden
    w_mat = torch.eye(hidden, dtype=torch.int8)[cols].repeat(1, 2, 1).transpose(1, 2)
    w = torch_npu.npu_format_cast(pack_int4(w_mat).npu(), ACL_FORMAT_FRACTAL_NZ).view(torch.int32)
    ids = {
        "spread": rows % experts,
        "padded": torch.arange(min(31, m)) % max(experts - 3, 1),
        "single": torch.full((m,), experts // 2, dtype=torch.long),
        "sparse": torch.tensor([0, 2, 8, 13])[rows % 4],
        "zero": torch.empty(0, dtype=torch.long),
    }
    kwargs = dict(
        x=x.npu(),
        weight=[w],
        weight_scale=[torch.ones(experts, 2 * width).view(torch.int32).long().npu()],
        x_scale=x_scale.npu(),
        group_list_type=gl_type,
        weight_assist_matrix=[torch.full((experts, 2 * width), 8.0, device="npu")],
    )
    gl_buf = torch.empty(experts, dtype=torch.int64, device="npu")
    if use_graph:
        c0 = torch.bincount(ids[modes[0]], minlength=experts).to(torch.int64)
        gl_buf.copy_(c0.cumsum(0) if gl_type == 0 else c0)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(**kwargs, group_list=gl_buf)
    prev = None
    for mode in modes:
        counts = torch.bincount(ids[mode], minlength=experts).to(torch.int64)
        gl = (counts.cumsum(0) if gl_type == 0 else counts).npu()
        if use_graph:
            gl_buf.copy_(gl)
            graph.replay()
            codes, scales = captured
        else:
            codes, scales = torch.ops._C_ascend.grouped_matmul_swiglu_quant_v2(**kwargs, group_list=gl)
        assert codes.shape == (m, width) and scales.shape == (m,)
        codes_cpu, scales_cpu, valid = codes.cpu(), scales.cpu(), int(counts.sum())
        if valid > 0:
            eids = torch.repeat_interleave(torch.arange(experts), counts)
            proj = x[:valid].gather(1, cols[eids]).float() * x_scale[:valid, None]
            exp = torch.nn.functional.silu(proj) * proj
            exp_s = exp.abs().amax(dim=1) / 127
            torch.testing.assert_close(scales_cpu[:valid], exp_s, rtol=0.001, atol=1e-6)
            torch.testing.assert_close(codes_cpu[:valid], (exp / exp_s[:, None]).round().to(torch.int8), rtol=0, atol=0)
        if use_graph and prev is not None and valid < m:
            torch.testing.assert_close(codes_cpu[valid:], prev[0][valid:], rtol=0, atol=0)
            torch.testing.assert_close(scales_cpu[valid:], prev[1][valid:], rtol=0, atol=0)
        prev = (codes_cpu, scales_cpu)
