# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.gdn_ascendc._lib import load_ops
from vllm_ascend.ops.gdn_ascendc.commit import try_commit
from vllm_ascend.ops.gdn_ascendc.verify import try_verify
from vllm_ascend.ops.tilelang.gdn_recoverssm_adapter import _triton_recurrent_verify as ref
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

pytestmark = pytest.mark.skipif(load_ops() is None, reason="Requires local Ascend 950 RecoverSSM build")


def test_commit():
    torch.manual_seed(123)
    for b in [1, 2, 7, 16, 32, 34, 35, 40, 68, 136]:
        for variant in range(3):
            p, h = b + 2, 2 if b != 34 else 32
            pad = 128 * variant
            s = torch.randn(p, h * 16384 + pad).bfloat16()
            r = torch.randn(p, h * 1542 + pad) * 0.1
            ids = torch.randperm(b, dtype=torch.int32) + 1 if variant else torch.arange(1, b + 1, dtype=torch.int32)
            if variant == 1:
                ids[0] = 0
            lens = (torch.arange(b, dtype=torch.int32) + variant + 3) % 7

            def sv(t, h=h, p=p):
                return t[:, : h * 16384].view(p, h, 128, 128)

            def rv(t, h=h, p=p):
                return t[:, : h * 1542].view(p, h, 6, 257)

            rv(r)[..., 256].uniform_(0.6, 1.0)
            for i, j in enumerate(ids):
                rv(r)[j, :, lens[i] :] = float("nan")
            ns = s.npu()
            nr = r.npu()
            pages = (sv(ns), rv(nr))
            cache = SimpleNamespace(state_pages=lambda pages=pages: pages)
            assert try_commit([cache], ids.npu(), lens.npu())
            out = ns.cpu()
            ref = s.clone()
            for i, j in enumerate(ids):
                if j == 0 or not lens[i]:
                    continue
                a = sv(s)[j].float()
                u = torch.zeros_like(a)
                d = torch.ones(h, 1, 1)
                for t in reversed(range(int(lens[i]))):
                    rec = rv(r)[j, :, t, :]
                    u.addcmul_(rec[:, :128, None], rec[:, None, 128:256] * d)
                    d *= rec[:, 256, None, None]
                sv(ref)[j] = (a * d + u).bfloat16()
            torch.testing.assert_close(out, ref, atol=2e-5, rtol=0.008)
            assert (
                torch.equal(out[0], s[0])
                and torch.equal(out[-1], s[-1])
                and torch.equal(out[:, h * 16384 :], s[:, h * 16384 :])
            )


def test_verify():
    init_device_properties_triton()
    torch.manual_seed(9)
    for batch in [1, 8, 34, 36, 40]:
        for mix in [0, 1]:
            lens = [6 if not mix else i % 7 for i in range(batch)]
            lens[0] = 6
            nt = sum(lens)

            def rand(*shape):
                return torch.randn(*shape, dtype=torch.bfloat16, device="npu")

            q, k, v = rand(1, nt, 48, 128).split([8, 8, 32], 2)
            a, b = rand(nt, 64).split([32, 32], 1)
            args = (rand(32).float(), a, b, rand(32), q, k, v)
            s = rand(batch + 1, 32, 128, 128)
            r = torch.zeros(batch + 1, 32, 6, 257, device="npu")
            ids = torch.arange(1, batch + 1, dtype=torch.int32, device="npu")
            offsets = torch.tensor([0] + lens, dtype=torch.int32).cumsum(0, dtype=torch.int32).npu()
            kw = dict(
                checkpoint_state=s,
                query_start_loc=offsets,
                state_indices=ids,
                spec_query_len=6,
                scale=128**-0.5,
                softplus_beta=1.0,
                softplus_threshold=20.0,
                use_qk_l2norm_in_kernel=True,
            )
            r2 = r.clone()
            y = ref(*args, **kw, replay_cache=r, out=torch.zeros_like(v).contiguous())
            z = try_verify(*args, **kw, replay_cache=r2, out=torch.zeros_like(v).contiguous())
            assert z is not None
            for tag, x, w in [("out", y, z), ("replay", r, r2)]:
                torch.testing.assert_close(x, w, atol=0.016 if tag == "out" else 0.002, rtol=0.016)


def test_shared_slot_commit(monkeypatch):
    from vllm_ascend.attention import recoverssm_gdn as gdn
    from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMMetadata
    from vllm_ascend.ops.gdn_ascendc.packed import batch_commits

    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)
    torch.manual_seed(42)

    def layer():
        state = torch.randn(7, 4, 128, 128, dtype=torch.bfloat16, device="npu")
        replay = torch.randn(7, 4, 6, 257, device="npu") * 0.01
        conv = torch.randn(7, 768, 8, dtype=torch.bfloat16, device="npu")
        return SimpleNamespace(kv_cache=(conv, state, replay), num_k_heads=1, tp_size=1)

    layers = [layer(), layer()]

    def make_meta(ids, offsets, mapping):
        def vec(values):
            return torch.tensor(values, dtype=torch.int32, device="npu")

        m = object.__new__(AscendGDNRecoverSSMMetadata)
        m.num_spec_decodes = 3
        m.recoverssm_context = gdn.GDNRecoverSSMCommitContext.create(layers, spec_query_len=6, max_num_reqs=3)
        m.recoverssm_commit = SimpleNamespace(
            state_indices=vec(ids)[:, None],
            query_start_loc=vec(offsets),
            request_indices=None if mapping is None else vec(mapping),
            block_table=None,
            block_size=None,
            num_computed_tokens=None,
        )
        return m

    step = (make_meta([3, 1, 0], [0, 6, 8, 14], None), make_meta([2, 4, 5], [0, 1, 7, 12], [1, 2, 0]))
    counts = torch.tensor([6, 3, 0], dtype=torch.int32, device="npu")
    pages = [page for item in layers for page in item.kv_cache]
    initial = [page.clone() for page in pages]
    for m in step:
        m.commit_recoverssm_state(counts)
    reference = [page.clone() for page in pages]
    for page, saved in zip(pages, initial):
        page.copy_(saved)
    packed = batch_commits(step)
    assert len(packed) == 1
    packed[0].commit_recoverssm_state(counts)
    for page, expected in zip(pages, reference):
        torch.testing.assert_close(page, expected, rtol=0, atol=0)
    layers[1] = layer()
    distinct = make_meta([2, 4, 5], [0, 1, 7, 12], None)
    assert len(batch_commits((step[0], distinct))) == 2
    step[0].recoverssm_commit.block_table = counts[:, None]
    assert batch_commits(step) is step


def test_device_commit_lengths():
    from vllm_ascend.attention.gdn_recoverssm_metadata import (
        AscendGDNRecoverSSMAttentionBackend as backend,
    )
    from vllm_ascend.attention.gdn_recoverssm_metadata import (
        AscendGDNRecoverSSMMetadataBuilder,
    )

    builder = object.__new__(AscendGDNRecoverSSMMetadataBuilder)
    config = SimpleNamespace(use_replayssm=True, enable_prefix_caching=False)
    assert backend.supports_device_commit_lengths(builder, config)
    assert not backend.supports_device_commit_lengths(object(), config)
    config.enable_prefix_caching = True
    assert not backend.supports_device_commit_lengths(builder, config)
