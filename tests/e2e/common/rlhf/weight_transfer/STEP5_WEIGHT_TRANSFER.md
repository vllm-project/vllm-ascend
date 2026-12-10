# Step5 weight-transfer regression tests

The Step5 lanes follow [PR #19328](https://github.com/vllm-project/vllm-ascend/pull/19328):
model-specific fixture handling feeds the shared weight-transfer transactions,
server lifecycle and startup-load oracle. They replace #19846's standalone
HTTP/subprocess runners and old `state_transitions` entry points.

## Test matrix

| Lane | Inference | Trainer | Requests | Update lifecycle |
| --- | --- | --- | --- | --- |
| Text IPC | TP4, four NPUs | One producer per inference NPU | Two text prompts | Level-2 sleep, weights wake, START/LOAD/FINISH, KV wake; twice |
| VL IPC | TP4, four NPUs | One producer per inference NPU | Two text prompts and one image request | Same shared IPC lifecycle; twice |
| Text HCCL (manual) | TP4, four NPUs | One separate NPU | Two text prompts | Pause, START/LOAD/FINISH, resume; twice |

The regular IPC entry covers unpacked transfer. The explicit manual matrix
adds packed text/VL IPC and unpacked/packed text HCCL. It does not remove the
shared packed CI skip policy. HCCL VL is not part of this matrix.

Both servers use BF16, `FULL_DECODE_ONLY` with capture size 1, NZ disabled,
the same tokenizer and config, and no layer overrides. The live server starts
with dummy weights. Every update must exactly match an independent normal
startup load's output and token logprobs; dummy output must differ.
Prefix caching is disabled, and the VL case also disables processor caching.
The fixture uses an 8192-token context limit and one concurrent sequence.
One text prompt contains 4608 explicit token IDs. With the native 8-token
regions and top-k of 512, its later queries have more history regions than
the selection budget, so the scorer must choose a subset. The other text
prompt remains short; VL additionally performs an image request.

The native checkpoint has four full-attention KV heads. Ascend Step5 DSA
requires exactly one local KV head, so these lanes use TP4. IPC needs four
NPUs. Existing model cases retain the IPC TP2 default. HCCL needs five NPUs:
four inference ranks and one separate trainer. Its shared runner retains TP1
inference plus one trainer for cases that do not specify a TP size.

## Checkpoint contract

Supply complete, reduced, non-quantized local checkpoints. Reduction must already
be reflected in both config and tensors. Keep real attention/indexer geometry,
router bias, shared and routed experts, normalization state, embeddings and
`lm_head`; use dimensions supported by TP4 for the IPC lanes. A VL checkpoint
additionally needs its vision tower, projector, tokenizer, processor and chat
template assets. The trainer payload and rollout allocation must fit the test
devices. These files must remain unchanged throughout the pytest session.

`Step5CheckpointSource` implements the current `WeightSource` contract:
cached `ParamMeta` metadata and re-iterable `iter_full()` tensors. It reads one
tensor at a time and retains native names, shapes, values and dtypes, including
FP32 router/norm state and integer buffers. Transport may retain device tensors
until completion; streaming from disk is not a guarantee of bounded device use.

The reference exposes the original checkpoint files and assets through temporary
links. It does not regenerate its checkpoint through the transfer iterator, so
a transfer-side omission or conversion cannot also modify the reference.
The factory is picklable for IPC spawn; the reference cache distinguishes fixture
paths. The source rejects seed changes because a fixed checkpoint cannot supply
the alternating payloads required by the shared direct-reload test.

Metadata checks catch wrong architecture, quantized/mixed unsupported dtypes,
missing required component families, empty checkpoints and missing indexed data.
They do not prove that every runtime parameter is present: normal startup and
real NPU regression remain required. Missing CLI options skip explicitly;
configured invalid checkpoints and startup/update failures fail.

## Run

From the repository root in a matched vLLM/vllm-ascend NPU environment:

```bash
pytest -sv tests/e2e/pull_request/four_card/rlhf/weight_transfer/ipc/test_step5_ipc.py \
  --step5-text-checkpoint /fixtures/step5-text-bf16 \
  --step5-vl-checkpoint /fixtures/step5-vl-bf16

TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/distributed/weight_transfer/test_step5_weight_source.py \
  tests/ut/distributed/weight_transfer/test_e2e_ipc_peers.py \
  tests/ut/models/test_step5_vl.py
```

For the additional manual matrix, explicitly name the following file. Use
`-k ipc` with four NPUs or `-k hccl` with five NPUs; omitting the filter runs
all four cases and requires five NPUs. Keep the fixture options as above.

```bash
pytest -sv tests/e2e/common/rlhf/weight_transfer/step5_manual.py -k hccl \
  --step5-text-checkpoint /fixtures/step5-text-bf16
```

This file deliberately does not match the automatic `test_*.py` collection
pattern. The available A5 CI partition has four NPUs, so the five-NPU HCCL
matrix requires a separately allocated validation host. A manual pass does
not enable either HCCL scheduling or packed lanes in the regular CI suite.

The shared runners map parent logical devices to server physical visibility;
there is no Step5-specific device-numbering or transport implementation.
The CI selector routes this file to the existing A5 four-card runner because
the native IndexerRegionScore implementation targets Ascend 950. CI must also
provision both fixtures and supply the two options, for example through pytest's
standard `PYTEST_ADDOPTS` setting in that runner's test environment:

```bash
export PYTEST_ADDOPTS="--step5-text-checkpoint /fixtures/step5-text-bf16 --step5-vl-checkpoint /fixtures/step5-vl-bf16"
```

Those paths must exist inside the CI container; a path on a separate validation
host is not sufficient. Runner routing alone does not provision model files.
Until fixtures are provisioned, the file remains opt-in rather than joining the
curated A5 suite. Collection or a skip is not NPU acceptance.
Validate on a platform with working Step5 graph operators;
this test change does not supply the experimental A3 operator/runtime fixes.

## Scope and validation

CPU regressions cover source identity/dtypes, sharded and repeated reads,
header-only metadata, independent reference assets, fixture rejection and
pickle transport. Multi-peer waiting tests cover partial joins, a shared timeout
and child failures. Loader regressions check that interleaved visual tensors and
a late `lm_head` still produce one complete language-model stream, with fresh
tensors in both load rounds.
HCCL topology regressions check the default TP1 and explicit TP4 layouts,
trainer separation, communicator size, and rejection of insufficient devices.

As in #19328, the VL lane exercises image inference after a complete payload
update. It does not isolate visual-only corruption/recovery from the old draft.
HCCL VL, alternate-payload direct reload, MTP, quantized payloads,
TP8/DP2/EP, incomplete update payloads and production performance are outside
this change. No model-quality or NPU-pass claim follows from CPU tests.
