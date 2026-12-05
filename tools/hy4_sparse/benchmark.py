import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend
from cann_ops_transformer import kv_quant_sparse_flash_attention

base = Path(__file__).resolve().parents[2] / "vllm_ascend/models/hy_v4_flash"
spec = importlib.util.spec_from_file_location("sparse_candidate", base / "sparse_catlass_kernel.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
torch.npu.set_device(7)
rows = int(sys.argv[1]) if len(sys.argv) > 1 else 32
length = 133141
torch.manual_seed(74)
device = "npu:7"
pages = (length + 63) // 64
kv = torch.zeros((pages * 64, 656), dtype=torch.uint8, device=device)
kv[:, :512] = (torch.randn((pages * 64, 512), device=device) * 0.1).to(torch.float8_e4m3fn).view(torch.uint8)
kv[:, 512:640] = (torch.randn((pages * 64, 64), dtype=torch.bfloat16, device=device) * 0.1).view(torch.uint8)
kv[:, 640:] = torch.ones((pages * 64, 4), device=device, dtype=torch.float32).view(torch.uint8)
kv = kv.view(pages, 64, 1, 656).view(torch.float8_e4m3fn)
q = torch.randn((rows, 32, 576), dtype=torch.bfloat16, device=device) * 0.1
indices = torch.randint(0, length, (rows, 1, 2048), dtype=torch.int32, device=device).sort(-1).values
indices[-1, :, -16:] = -1
sink = torch.randn(32, device=device, dtype=torch.float32)
table = torch.arange(pages, device=device, dtype=torch.int32).view(1, -1)
cu = torch.tensor([0, rows], device=device, dtype=torch.int32)
lens = torch.tensor([length], device=device, dtype=torch.int32)
scale = 256**-0.5
dense_kv = kv.view(-1, 656)[:length].clone().view(1, length, 1, 656)


def baseline():
    return kv_quant_sparse_flash_attention(
        q.unsqueeze(0),
        dense_kv,
        dense_kv,
        indices.unsqueeze(0),
        scale,
        2,
        2,
        sparse_block_size=1,
        layout_query="BSND",
        layout_kv="BSND",
        sparse_mode=0,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        sinks=sink,
    )[0].squeeze(0)


def candidate():
    return module._run_quant_mode2(
        q, kv, indices, table, cu, None, lens, None, sink, scale, 0, False, host_query_offsets=[0, rows]
    )[0]


expected = baseline()
actual = candidate()
torch.npu.synchronize()
diff = (expected.float() - actual.float()).abs()
print(
    json.dumps(
        {
            "rows": rows,
            "finite": bool(actual.isfinite().all()),
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
        }
    ),
    flush=True,
)
print(
    "per_query_max",
    diff.flatten(1).max(1).values.cpu().tolist()[:5],
    "last",
    float(diff[-1].max()),
    "equal_rows",
    int((diff.flatten(1).max(1).values == 0).sum()),
    flush=True,
)

for row in sorted(set([0, 1, 2, 3, rows // 2, rows - 2, rows - 1])):
    ids = indices[row, 0].long()
    records = kv.view(-1, 656).view(torch.uint8)[ids.clamp_min(0)]
    nope = records[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    scales = records[:, 640:].contiguous().view(torch.float32)
    nope = nope * scales.repeat_interleave(128, -1)
    rope = records[:, 512:640].contiguous().view(torch.bfloat16).float()
    keys = torch.cat((nope, rope), -1)
    logits = q[row].float() @ keys.T * scale
    logits[:, ids < 0] = -torch.inf
    probs = torch.cat((logits, sink[:, None]), -1).softmax(-1)[:, :-1]
    gold = probs @ nope
    print(
        "oracle",
        row,
        "base_max",
        float((expected[row].float() - gold).abs().max()),
        "candidate_max",
        float((actual[row].float() - gold).abs().max()),
        "base_rmse",
        float((expected[row].float() - gold).square().mean().sqrt()),
        "candidate_rmse",
        float((actual[row].float() - gold).square().mean().sqrt()),
        flush=True,
    )
for name, fn in [("baseline", baseline), ("candidate", candidate)]:
    for _ in range(2):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(10):
        fn()
    torch.npu.synchronize()
    print(name, (time.perf_counter() - start) * 1000 / 10, flush=True)
