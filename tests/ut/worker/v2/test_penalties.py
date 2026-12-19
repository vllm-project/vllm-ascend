# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Host-side unit tests for the MRV2 penalties launcher.

These run on CPU. ``_penalties_kernel`` is replaced by a fake that records the
grid and arguments instead of launching, so what is under test is everything
``apply_penalties`` decides before the launch -- the grid, the derived tile
split, the empty-batch guard -- plus the partition arithmetic the kernel
mirrors and the specialization policy of the kernel signature.

Device numerics (bit-exactness, dtypes, vocabulary tails, speculative decoding)
are covered by
``tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_penality.py``,
which needs an NPU and so cannot live here.
"""

import ast
import inspect
from collections.abc import Callable

import pytest
import torch

from vllm_ascend.worker.v2.sample import penalties
from vllm_ascend.worker.v2.sample.penalties import VOCAB_BLOCK_SIZE, apply_penalties

# Positional arguments the launcher passes, after the pointer/stride block.
_VOCAB_SIZE_ARG = -3
_TOTAL_TILES_ARG = -2
_TILES_PER_WORKER_ARG = -1
_NUM_POSITIONAL_ARGS = 15


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _signed_bit(token: int) -> int:
    """Bit ``token % 32`` as a value that fits a signed int32 tensor.

    ``1 << 31`` does not fit int32; expressing it as ``(1 << 31) - (1 << 32)``
    keeps the same bit pattern without relying on wraparound conversion.
    """
    bit = 1 << (token % 32)
    return bit if bit < 2**31 else bit - 2**32


class _FakeKernel:
    """Records each launch instead of running it."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        def launch(*args: object, **kwargs: object) -> None:
            self.calls.append((grid, args, kwargs))

        return launch

    @property
    def grid(self) -> tuple[int, ...] | None:
        return self.calls[-1][0] if self.calls else None

    @property
    def args(self) -> tuple[object, ...] | None:
        return self.calls[-1][1] if self.calls else None

    @property
    def kwargs(self) -> dict[str, object] | None:
        return self.calls[-1][2] if self.calls else None


def _inputs(num_tokens: int, vocab_size: int) -> tuple[torch.Tensor, ...]:
    """CPU tensors shaped the way ``apply_penalties`` expects them."""
    rows = max(num_tokens, 1)
    return (
        torch.zeros(num_tokens, vocab_size),
        torch.zeros(num_tokens, dtype=torch.int32),
        torch.zeros(rows, 8, dtype=torch.int32),
        torch.zeros(num_tokens, dtype=torch.int32),
        torch.ones(rows),
        torch.zeros(rows),
        torch.zeros(rows),
        torch.zeros(rows, _cdiv(vocab_size, 32), dtype=torch.int32),
        torch.zeros(rows, vocab_size, dtype=torch.int32),
    )


@pytest.fixture
def fake_kernel(monkeypatch: pytest.MonkeyPatch) -> _FakeKernel:
    fake = _FakeKernel()
    monkeypatch.setattr(penalties, "_penalties_kernel", fake)
    return fake


def _set_cores(monkeypatch: pytest.MonkeyPatch, num_cores: int) -> None:
    """get_vectorcore_num() asserts unless device properties were initialised,
    which does not happen on CPU, so pin it the way the other worker UTs do."""
    monkeypatch.setattr(penalties, "get_vectorcore_num", lambda: num_cores)


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------
@pytest.mark.parametrize("num_cores", [1, 48, 64])
@pytest.mark.parametrize("num_tokens", [1, 256])
def test_grid_is_one_program_per_vector_core(
    fake_kernel: _FakeKernel,
    monkeypatch: pytest.MonkeyPatch,
    num_cores: int,
    num_tokens: int,
) -> None:
    """The grid is the core count, independent of batch size.

    This is the property that makes the launch shape stable across serving
    inputs; the work split moves into the kernel instead of the grid.
    """
    _set_cores(monkeypatch, num_cores)
    apply_penalties(*_inputs(num_tokens, 151936))
    assert fake_kernel.grid == (num_cores,)


def test_empty_batch_does_not_launch(fake_kernel: _FakeKernel, monkeypatch: pytest.MonkeyPatch) -> None:
    """num_tokens == 0 must return before launching, not launch zero work."""
    _set_cores(monkeypatch, 48)
    apply_penalties(*_inputs(0, 151936))
    assert fake_kernel.calls == []


# --------------------------------------------------------------------------
# Derived arguments
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "num_tokens,vocab_size",
    [
        (1, 151936),  # 38 blocks, fewer tiles than cores
        (8, 151936),
        (256, 151936),
        (8, 152064),  # 38 blocks, different tail
        (8, 16384),  # 4 blocks, exact multiple of the tile width
        (8, 1000),  # single block
    ],
)
def test_tile_split_matches_the_vocab_blocking(
    fake_kernel: _FakeKernel,
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    vocab_size: int,
) -> None:
    _set_cores(monkeypatch, 48)
    apply_penalties(*_inputs(num_tokens, vocab_size))

    n_blocks = _cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    args, kwargs = fake_kernel.args, fake_kernel.kwargs
    assert args is not None and kwargs is not None
    assert len(args) == _NUM_POSITIONAL_ARGS
    assert args[_VOCAB_SIZE_ARG] == vocab_size
    assert args[_TOTAL_TILES_ARG] == num_tokens * n_blocks
    assert args[_TILES_PER_WORKER_ARG] == _cdiv(num_tokens * n_blocks, 48)
    assert kwargs == {"NUM_VOCAB_BLOCKS": n_blocks, "BLOCK_SIZE": VOCAB_BLOCK_SIZE}


# --------------------------------------------------------------------------
# Partition
# --------------------------------------------------------------------------
def _worker_tiles(start: int, end: int, n_blocks: int) -> list[tuple[int, int]]:
    """Replay one program's loops, mirroring ``_penalties_kernel``."""
    if start >= end:
        return []
    out: list[tuple[int, int]] = []
    for token_idx in range(start // n_blocks, (end - 1) // n_blocks + 1):
        row_base = token_idx * n_blocks
        lo = max(start - row_base, 0)
        hi = min(end - row_base, n_blocks)
        out.extend((token_idx, block) for block in range(lo, hi))
    return out


@pytest.mark.parametrize("num_cores", [1, 7, 48])
@pytest.mark.parametrize("num_tokens,vocab_size", [(1, 151936), (5, 151936)])
def test_the_launchers_split_covers_every_tile_exactly_once(
    fake_kernel: _FakeKernel,
    monkeypatch: pytest.MonkeyPatch,
    num_cores: int,
    num_tokens: int,
    vocab_size: int,
) -> None:
    """Replay the kernel's loops over the split the launcher actually chose.

    Every tile must be owned by one program: that is why no atomics are needed.
    The bounds are taken from the recorded launch rather than recomputed, so a
    change to ``tiles_per_worker`` fails here. The kernel's own indexing is
    still only mirrored, and is proven on device by the worker-invariance test
    in tests/e2e/nightly.
    """
    _set_cores(monkeypatch, num_cores)
    apply_penalties(*_inputs(num_tokens, vocab_size))

    args, kwargs, grid = fake_kernel.args, fake_kernel.kwargs, fake_kernel.grid
    assert args is not None and kwargs is not None and grid is not None
    # The recorded arguments are opaque, so narrow them before doing arithmetic.
    total_tiles = args[_TOTAL_TILES_ARG]
    tiles_per_worker = args[_TILES_PER_WORKER_ARG]
    n_blocks = kwargs["NUM_VOCAB_BLOCKS"]
    assert isinstance(total_tiles, int)
    assert isinstance(tiles_per_worker, int)
    assert isinstance(n_blocks, int)

    covered: list[tuple[int, int]] = []
    for program_idx in range(grid[0]):
        lo = program_idx * tiles_per_worker
        covered.extend(_worker_tiles(lo, min(lo + tiles_per_worker, total_tiles), n_blocks))

    expected = {(t, b) for t in range(num_tokens) for b in range(n_blocks)}
    assert len(covered) == len(expected), "a tile is covered twice or not at all"
    assert set(covered) == expected


# --------------------------------------------------------------------------
# Specialization policy
# --------------------------------------------------------------------------
def _kernel_params() -> dict[str, str | None]:
    """Argument name -> annotation source, read from the module's own AST.

    Read from source rather than from the JITFunction so the assertion does
    not depend on triton internals, which differ between versions.
    """
    tree = ast.parse(inspect.getsource(penalties))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_penalties_kernel":
            return {arg.arg: (ast.unparse(arg.annotation) if arg.annotation else None) for arg in node.args.args}
    raise AssertionError("_penalties_kernel not found")


def test_only_structural_arguments_are_constexpr() -> None:
    """Workload values stay runtime; only tile geometry is compile-time.

    Every distinct ``tl.constexpr`` value compiles its own kernel, so a value
    that moves with batch size must not be annotated. ``NUM_VOCAB_BLOCKS`` and
    ``BLOCK_SIZE`` are fixed per model and shape the loops, so they stay.
    """
    params = _kernel_params()
    constexpr = {n for n, ann in params.items() if ann and ann.endswith("constexpr")}
    assert constexpr == {"NUM_VOCAB_BLOCKS", "BLOCK_SIZE"}


@pytest.mark.parametrize("name", ["vocab_size", "total_tiles", "tiles_per_worker"])
def test_batch_dependent_arguments_are_runtime(name: str) -> None:
    """These change with the serving input; annotating one would recompile."""
    params = _kernel_params()
    assert name in params, f"{name} is no longer a kernel argument"
    assert params[name] is None, f"{name} must stay a runtime argument"


# --------------------------------------------------------------------------
# Reference implementation (CPU parity oracle)
#
# ``apply_penalties_torch`` is the plain-torch twin of ``_penalties_kernel``.
# The device test compares the Triton kernel against it; the cases below pin
# the oracle itself on CPU, because every device check is only as good as the
# oracle it compares against. They also run on the CPU CI, where the Triton
# kernel cannot be launched at all.
# --------------------------------------------------------------------------
def _penalty_inputs(
    num_tokens: int,
    vocab_size: int,
    *,
    pos: list[int] | None = None,
    token_ids: list[int] | None = None,
    states: list[int] | None = None,
    num_states: int | None = None,
    prompt_tokens: list[list[int]] | None = None,
    output_tokens: list[list[int]] | None = None,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
) -> tuple[torch.Tensor, ...]:
    """Build CPU inputs shaped the way ``apply_penalties`` expects them.

    ``states[i]`` is the request state row ``i`` belongs to. ``pos[i]`` is the
    row's local position inside its speculative group, so it is 0 when the row
    opens a group and the row index minus the state's first row otherwise.
    ``prompt_tokens[s]`` / ``output_tokens[s]`` are the known token ids of
    state ``s``; repeated ids add up in the output counts.
    """
    pos = [0] * num_tokens if pos is None else pos
    states = states if states is not None else [i - p for i, p in enumerate(pos)]
    num_states = max(num_states or 0, max(states) + 1)
    num_words = _cdiv(vocab_size, 32)
    packed = torch.zeros(num_states, num_words, dtype=torch.int32)
    for state, ids in enumerate(prompt_tokens or []):
        for token in ids:
            packed[state, token // 32] |= _signed_bit(token)
    counts = torch.zeros(num_states, vocab_size, dtype=torch.int32)
    for state, ids in enumerate(output_tokens or []):
        for token in ids:
            counts[state, token] += 1
    return (
        torch.arange(num_tokens * vocab_size, dtype=torch.float32).reshape(num_tokens, vocab_size) / vocab_size - 0.5,
        torch.tensor(states, dtype=torch.int32),
        torch.tensor(token_ids if token_ids is not None else list(range(num_tokens)), dtype=torch.int32),
        torch.tensor(pos, dtype=torch.int32),
        torch.full((num_states,), repetition_penalty),
        torch.full((num_states,), frequency_penalty),
        torch.full((num_states,), presence_penalty),
        packed,
        counts,
    )


def test_reference_is_a_no_op_without_any_penalty() -> None:
    """rep=1, freq=0, pres=0 leaves logits bit-identical, known tokens included."""
    logits, *rest = _penalty_inputs(1, 64, prompt_tokens=[[0, 1, 2]], output_tokens=[[3]])
    out = penalties.apply_penalties_torch(logits.clone(), *rest)
    torch.testing.assert_close(out, logits, rtol=0, atol=0)


def test_reference_skips_a_neutral_request_in_a_mixed_batch() -> None:
    """Only the penalised request changes; the neutral neighbour keeps its logits."""
    logits, *rest = _penalty_inputs(2, 64, prompt_tokens=[[1], []], output_tokens=[[2], [3]], repetition_penalty=1.5)
    rep = rest[3].clone()
    rep[1] = 1.0
    rest = (rest[0], rest[1], rest[2], rep, *rest[4:])
    out = penalties.apply_penalties_torch(logits.clone(), *rest)
    torch.testing.assert_close(out[1], logits[1], rtol=0, atol=0)
    assert not torch.equal(out[0], logits[0])


@pytest.mark.parametrize(
    "config",
    [
        (2.0, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (1.0, 0.0, 0.5),
        (2.0, 0.5, 0.5),
        (0.5, 0.5, 0.5),
    ],
    ids=["rep", "freq", "pres", "all", "all_rep_below_one"],
)
def test_reference_matches_the_formula(config: tuple[float, float, float]) -> None:
    """Hand-computed expectation for a single request, positive and negative logits alike."""
    rep, freq, pres = config
    logits, *rest = _penalty_inputs(
        1,
        8,
        prompt_tokens=[[1]],
        output_tokens=[[2, 2, 3]],
        repetition_penalty=rep,
        frequency_penalty=freq,
        presence_penalty=pres,
    )
    logits = torch.tensor([[2.0, -3.0, 4.0, -1.0, 0.0, 1.0, -2.0, 3.0]])
    out = penalties.apply_penalties_torch(logits.clone(), *rest)[0]

    # Tokens 1, 2, 3 appear in the prompt or the output, the rest are untouched.
    scale = torch.tensor([1.0, rep, rep, rep, 1.0, 1.0, 1.0, 1.0])
    expected = torch.where(logits[0] > 0, logits[0] / scale, logits[0] * scale)
    counts = torch.tensor([0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    expected = expected - freq * counts
    expected = expected - pres * (counts > 0).float()
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("score", [1e-6, 12.5, 0.0, -1e-6, -12.5])
def test_reference_repetition_penalty_uses_the_sign_of_the_logit(score: float) -> None:
    """Positive logits divide by the penalty and non-positive logits multiply by it."""
    logits, *rest = _penalty_inputs(1, 4, prompt_tokens=[[0]], repetition_penalty=10.0)
    logits[0, 0] = score
    out = penalties.apply_penalties_torch(logits.clone(), *rest)[0]
    expected = score / 10.0 if score > 0 else score * 10.0
    assert out[0].item() == pytest.approx(expected)


def test_reference_counts_draft_tokens_from_earlier_rows_of_the_same_group() -> None:
    """Row i with local position p counts token_ids[i-p+1 .. i].

    ``expand_idx_mapping`` numbers a speculative group 0..p, so a row with p=1
    counts the token its predecessor produced while the group opener (p=0)
    counts nothing.
    """
    logits, *rest = _penalty_inputs(3, 16, pos=[0, 1, 2], token_ids=[0, 5, 7], num_states=1, frequency_penalty=1.0)
    out = penalties.apply_penalties_torch(logits.clone(), *rest)
    assert out[1, 5].item() == pytest.approx(logits[1, 5].item() - 1.0)
    assert out[2, 5].item() == pytest.approx(logits[2, 5].item() - 1.0)
    assert out[2, 7].item() == pytest.approx(logits[2, 7].item() - 1.0)
    assert out[0, 5].item() == pytest.approx(logits[0, 5].item())


def test_reference_shares_the_base_counts_of_a_request_state() -> None:
    """Two rows of one state see the same base counts, and the state is not mutated."""
    logits, *rest = _penalty_inputs(
        2, 16, states=[0, 0], num_states=1, output_tokens=[[1, 1, 1]], frequency_penalty=1.0
    )
    out = penalties.apply_penalties_torch(logits.clone(), *rest)
    assert out[0, 1].item() == pytest.approx(logits[0, 1].item() - 3.0)
    assert out[1, 1].item() == pytest.approx(logits[1, 1].item() - 3.0)
    assert rest[-1][0, 1].item() == 3


@pytest.mark.parametrize(
    "vocab_size,set_tokens",
    [
        (1, [0]),
        (7, [0, 6]),
        (31, [0, 30]),
        (32, [0, 31]),
        (33, [0, 31, 32]),
        (65, [1, 32, 63, 64]),
        (151936, [0, 127, 128, 4095, 4096, 151935]),
    ],
)
def test_decode_prompt_bin_mask_handles_unpacked_bit_positions(vocab_size: int, set_tokens: list[int]) -> None:
    """Bit ``b`` of word ``w`` is vocabulary id ``w*32+b``, for a partial last word too."""
    packed = torch.zeros(1, _cdiv(vocab_size, 32), dtype=torch.int32)
    for token in set_tokens:
        packed[0, token // 32] |= _signed_bit(token)
    decoded = penalties.decode_prompt_bin_mask(packed, vocab_size)
    assert decoded.shape == (1, vocab_size)
    assert decoded[0].nonzero(as_tuple=False).flatten().tolist() == sorted(set_tokens)


def test_decode_prompt_bin_mask_ignores_bits_past_vocab_size() -> None:
    """A tail word may carry garbage above vocab_size; it must not reach the mask."""
    packed = torch.zeros(1, _cdiv(66, 32), dtype=torch.int32)
    for token in range(64):
        packed[0, token // 32] |= _signed_bit(token)
    decoded = penalties.decode_prompt_bin_mask(packed, 66)
    assert decoded.shape == (1, 66)
    assert int(decoded.sum()) == 64


# --------------------------------------------------------------------------
# Alignment with the vllm-core (GPU) kernel semantics
#
# The vLLM-core kernel (``vllm/v1/worker/gpu/sample/penalties.py``) walks the
# vocabulary in 2-D tiles and tests ``output_bin_counts > 0`` for the presence
# mask. The oracle above is written per token instead. Both must land on the
# same logits, so these cases run a literal transcription of the GPU kernel
# block by block against the oracle.
# --------------------------------------------------------------------------
def _upstream_gpu_block_sim(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Literal CPU transcription of the vllm-core 2-D ``_penalties_kernel``."""
    out = logits.to(torch.float32).clone()
    num_tokens, vocab_size = out.shape
    for token_idx in range(num_tokens):
        req_state_idx = int(expanded_idx_mapping[token_idx].item())
        rep = float(repetition_penalty[req_state_idx].item())
        freq = float(frequency_penalty[req_state_idx].item())
        pres = float(presence_penalty[req_state_idx].item())
        use_rep = rep != 1.0
        use_freq = freq != 0.0
        use_pres = pres != 0.0
        if not (use_rep or use_freq or use_pres):
            continue
        pos = int(expanded_local_pos[token_idx].item())
        start_idx = token_idx - pos
        for block_idx in range(_cdiv(vocab_size, block_size)):
            block = torch.arange(block_idx * block_size, min((block_idx + 1) * block_size, vocab_size))
            row = out[token_idx, block]
            counts = output_bin_counts[req_state_idx, block].to(torch.int32).clone()
            for prev_pos in range(pos):
                prev_token = int(token_ids[start_idx + prev_pos + 1].item())
                counts = counts + (block == prev_token).to(torch.int32)
            # The GPU kernel tests > 0, not != 0.
            counts_mask = counts > 0
            if use_rep:
                packed_block = block_idx * block_size // 32 + torch.arange(block_size // 32)
                prompt_mask = torch.zeros(block_size, dtype=torch.bool)
                valid_words = packed_block < _cdiv(vocab_size, 32)
                words = prompt_bin_mask[req_state_idx, packed_block[valid_words]].to(torch.int32)
                bits = ((words.unsqueeze(-1) >> torch.arange(32, dtype=torch.int32)) & 1).to(torch.bool)
                flat = bits.reshape(-1)
                prompt_mask[: min(flat.numel(), block.numel())] = flat[: block.numel()]
                prompt_mask = prompt_mask[: block.numel()]
                scale = torch.where(prompt_mask | counts_mask, rep, 1.0)
                row.mul_(torch.where(row > 0, 1.0 / scale, scale))
            row.sub_(freq * counts.to(row.dtype))
            row.sub_(pres * counts_mask.to(row.dtype))
            out[token_idx, block] = row
    return out


def _rand_penalty_inputs(seed: int) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    vocab_size = 131  # deliberately less than one 4096 block and not a word multiple
    num_states = 3
    pos = [0, 1, 2, 0, 1, 0, 0]
    num_tokens = len(pos)
    states = [0, 0, 0, 1, 1, 2, 2]
    logits = (torch.randn(num_tokens, vocab_size, generator=g, dtype=torch.float32) * 2).contiguous()
    token_ids = torch.randint(0, vocab_size, (num_tokens,), generator=g, dtype=torch.int32)
    packed = torch.randint(-(2**31), 2**31 - 1, (num_states, _cdiv(vocab_size, 32)), generator=g, dtype=torch.int32)
    counts = torch.randint(0, 3, (num_states, vocab_size), generator=g, dtype=torch.int32)
    rep = torch.tensor([1.0, 1.4, 0.8])
    freq = torch.tensor([0.0, 0.25, 0.0])
    pres = torch.tensor([0.0, 0.0, 0.7])
    return (
        logits,
        torch.tensor(states, dtype=torch.int32),
        token_ids,
        torch.tensor(pos, dtype=torch.int32),
        rep,
        freq,
        pres,
        packed,
        counts,
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_oracle_matches_the_upstream_gpu_kernel_semantics(seed: int) -> None:
    """The oracle and a literal GPU-kernel transcription must agree exactly."""
    inputs = _rand_penalty_inputs(seed)
    oracle = penalties.apply_penalties_torch(*inputs)
    gpu_sim = _upstream_gpu_block_sim(*inputs, block_size=32)  # small blocks to exercise the boundary
    assert torch.equal(oracle, gpu_sim), f"max abs diff={(oracle - gpu_sim).abs().max().item()}"


@pytest.mark.parametrize("block_size", [32, 64, 128, 8192])
def test_oracle_is_independent_of_the_vocab_block_size(block_size: int) -> None:
    """The GPU kernel's result must not depend on its block size, and neither must the oracle.

    The block size has to be a multiple of 32 (one bit per vocabulary id): the
    GPU kernel derives ``block_idx * BLOCK_SIZE // 32`` packed bitmap words per
    tile, so a smaller block cannot address the packed prompt mask at all.
    """
    inputs = _rand_penalty_inputs(7)
    oracle = penalties.apply_penalties_torch(*inputs)
    gpu_sim = _upstream_gpu_block_sim(*inputs, block_size=block_size)
    assert torch.equal(oracle, gpu_sim)
