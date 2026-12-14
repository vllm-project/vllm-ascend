# MiniMax M3 Flash prefill kernels on A3

These optional kernels serve a dedicated A3 prefill worker. The regular wheel build
does not compile them. Leave `enable_a3_fused_prefill` off for decode, mixed batches
and deployments with KV transfer.

## Build from a checkout

Use the same AArch64 container and Python environment as the worker. The build
requires CANN 9.3.0.P253 with its Ascend C operator headers, Bisheng, g++, GNU
binutils, Python 3.10 or newer with development headers, PyTorch and torch_npu.
The numerical checks also use cann_ops_transformer.

Run from the repository root in Bash.

```bash
set -e
source /usr/local/Ascend/cann/set_env.sh
cd csrc/minimax_m3/a3_prefill
bash build.sh --check
out=$(mktemp -d /tmp/minimax-a3.XXXXXXXX)
bash build.sh "$out"
(cd "$out" && sha256sum --check SHA256SUMS)
```

The build uses the P253 installation under `/usr/local/Ascend/cann-9.3.0.P253`.
For a different installation layout, pass `CANN_ROOT` to the build script. If the
operator headers are installed separately, set `OPS_ROOT` to the `ops_transformer/ascendc`
directory containing `msa_index_score`, `generic_block_sparse_attention`, `mega_moe` and
`common`. Both variables apply only to this build.

The script stages private copies of the headers in a temporary directory.
[MSA and GBSA specialization](specialize.py) uses line offsets pinned to the
P253 input hashes. [MegaMoE specialization](megamoe/specialize.py) generates
separate W4 and W8 variants. The build checks the generated hashes before
compilation. The `--check` option stops after this step. A mismatch indicates
incompatible inputs. The installed SDK stays unchanged.

| Library | Entry point | Role |
| --- | --- | --- |
| `cursor.so` | [launch_msa](msa/index_score.asc) | INT8 query and key with FP32 scales |
| `bf25.so` | [launch_msa](msa/index_score.asc) | BF16 query and key with FP32 accumulation |
| `m31_gbsa_padded.so` | [m31_launch](gbsa/attention.asc) | Paged C8 sparse attention |
| `fc3.so` | [m31_fc3 and m31_info](megamoe/fc3.asc) | Layers 3–56 with W4 routed and W8 shared experts |
| `fc8.so` | [m31_fc3 and m31_info](megamoe/fc3.asc) | Layers 57–59 with W8 routed and shared experts |
| `submit.so` | [submit_m, submit_g, submit_f and submit_i](queue/submit.cpp) | Submit work to the current torch_npu stream |

## Verify before installation

Run the device check on an available A3 device. Select its logical ID with
`--device`. The CPU check needs only PyTorch and covers the page mapping.

```bash
python3 -B verify.py --cpu
python3 -Bu verify.py "$out" --device 0 --steps {0..12}
```

Each step packs two or three requests into 16,384 query rows. The test uses a
117,760-token shared prefix and 13,312-token suffixes. It compares visible scores,
ordered page IDs, counts and BF16 attention outputs with the installed operators
through the submission queue. It also exercises tied scores. Each query page has
128 rows and selects 16 pages from a table with 1,040 columns.

The single-device test checks only the exported MegaMoE symbols. Numerical
validation of the expert kernels requires the worker's four-rank EP group and
symmetric memory. Compare active BF16 rows, finite values and expert counts with
the regular path on all four ranks.

## Install and enable

Use a stopped, editable checkout of this revision. Continue in the same shell
from `csrc/minimax_m3/a3_prefill`. Install into the [worker package](../../../vllm_ascend/models/minimax_m3/ops/a3_prefill)
on each prefill host.

```bash
target=../../../vllm_ascend/models/minimax_m3/ops/a3_prefill
test -f "$target/queue.py"
for lib in bf25.so cursor.so fc3.so fc8.so m31_gbsa_padded.so submit.so; do
    install -m 755 "$out/$lib" "$target/$lib"
done
(cd "$target" && sha256sum --check "$out/SHA256SUMS")
```

Add `"enable_a3_fused_prefill": true` to the existing `--additional-config` object.
Use eager TP4 × PP4, DP1, EP4, FC3 and static placement with 33 routed slots per
rank and one shared expert. Use 16,384-token chunks, a maximum context of 131,072
tokens, and no context parallelism. The tested C8 configuration keeps layers
0, 1, 2, 57, 58 and 59 in BF16.

The W4 path keeps transposed weights and workspace addresses for the worker's
lifetime. Use at most 4,096 rows per rank. Restart the worker before changing the
weights, placement or libraries. Weight reload and sleep/resume are unsupported.
