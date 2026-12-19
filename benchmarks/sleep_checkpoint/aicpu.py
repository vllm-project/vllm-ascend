# SPDX-License-Identifier: Apache-2.0
"""Exercise the same custom AICPU metadata kernel used by DeepSeek V4."""

import ctypes as c
import gc
import os
import sys
import time

import torch
import torch_npu

from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env(include_vendor_lib=True)
import vllm_ascend.vllm_ascend_C  # noqa: E402, F401

enable_custom_op()
dev, mode = int(sys.argv[1]), sys.argv[2]
torch.npu.set_device(dev)
lib = c.CDLL("./libcheckpoint.so")
nn = c.CDLL("libnnopbase.so")
lib.ckpt_backup.argtypes = lib.ckpt_restore.argtypes = [c.c_uint64]


def check(f, *args):
    rc = f(*args)
    print(f.__name__, rc, time.time(), flush=True)
    assert rc == 0


check(lib.ckpt_start, dev)
x = torch.arange(256).npu()


def run(batch=1):
    q, k, r = [
        torch.tensor(a, dtype=torch.int32, device="npu") for a in (list(range(batch + 1)), [64] * batch, [1] * batch)
    ]
    y = torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata(
        num_heads_q=64,
        num_heads_k=1,
        head_dim=128,
        topk=512 if batch == 4 else 32,
        quant_mode=2,
        cu_seqlens_q=q,
        seqused_k=k,
        cmp_residual_k=r,
        batch_size=batch,
        max_seqlen_q=1,
        max_seqlen_k=257,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=4,
        device=f"npu:{dev}",
    )
    torch.npu.synchronize()
    print("metadata", y.shape, y.cpu()[:12], flush=True)
    return y.cpu()


if os.getenv("CAPTURE_QLI"):
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        refs = [run(4) for _ in range(6)]
    torch.npu.synchronize()
ref = run()
if mode == "bind":
    bind = c.CDLL("./libqueue_context.so").ckpt_queue_bind
    bind.argtypes = [c.c_void_p, c.c_int]
for i in range(2):
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    if mode == "finalize":
        check(nn.aclnnFinalize)
    if mode == "aicpu":
        f = nn._ZN2op8internal18aclnnAicpuFinalizeEv
        f.restype = None
        f()
    if mode == "bind":
        check(bind, torch.npu.current_stream().npu_stream, 0)
    check(lib.ckpt_backup, 256 << 20)
    check(lib.ckpt_release)
    check(lib.ckpt_restore, 256 << 20)
    torch_npu._C._recovery_all_npu_stream(dev)
    check(lib.ckpt_unlock)
    if mode == "bind":
        check(bind, torch.npu.current_stream().npu_stream, 1)
    if mode == "finalize":
        check(nn.aclnnInit, None)
    assert torch.equal(x.cpu(), torch.arange(256))
    actual = run()
    if os.getenv("CAPTURE_QLI"):
        with torch.npu.stream(torch.npu.Stream()):
            for j in range(6):
                assert torch.equal(run(4), refs[j])
        torch.npu.synchronize()
        print("QLI 4 PASS", i)
    print("equal elements", (actual == ref).sum().item(), ref.numel())
    assert torch.equal(actual, ref)
print("AICPU PASS", mode)
