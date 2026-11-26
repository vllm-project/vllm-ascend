"""PoolQuant v2: flat-batch int8 KV quantization for the AscendStore pool.

v23.1 upgrade over v1: v1 quantized per segment (4 kernels/segment,
88us/seg -- 50x kernel floor). v2 flattens each transfer BATCH:

  put:   torch.cat(all segment views)            # 1 op
         npu_dynamic_quant(flat)                 # 1 op
         foreach copy payload+scale to staging  # 2 op groups
  get:   one fused dequant (f32 mul + bf16 cast) # 1 op
         foreach scatter back to segment views   # 1 op group

Object layout per key (row): [ payload n*dkv int8 | scale n*4 f32 ].
Each engine segment maps to TWO wire segments (its payload slice and
its scale slice). Staging is one contiguous payload area + one scale
area across the whole batch; (addr,size,offset) triples point into it.

Wire bytes: n*(dkv+4) vs bf16 n*dkv*2  (-49.65% @ dkv=576).
S0/v22.4 accuracy: per-element 3e-3, e2e attention 2.3e-4..6.1e-4.
"""

import torch
import torch_npu

Q8_PREFIX = "q8:"


def q8_key(key: str) -> str:
    return key if key.startswith(Q8_PREFIX) else Q8_PREFIX + key


def is_q8_key(key: str) -> bool:
    return key.startswith(Q8_PREFIX)


class PoolQuant:
    def __init__(self, dkv: int, max_staging_bytes: int, device: str = "npu"):
        if dkv % 16:
            raise ValueError("dkv must be 16-aligned")
        self.dkv = int(dkv)
        self.wire_per_token = self.dkv + 4
        self.bf16_per_token = self.dkv * 2
        if max_staging_bytes % 512:
            raise ValueError("staging must be 512-aligned")
        self.max_staging_bytes = int(max_staging_bytes)
        self._buf = torch.empty(self.max_staging_bytes, dtype=torch.uint8, device=device)
        self._base = self._buf.data_ptr()
        self._cursor = 0
        self.backend = None

    def n_tokens(self, bf16_bytes: int) -> int:
        if bf16_bytes % self.bf16_per_token:
            raise ValueError("segment size not whole tokens")
        return bf16_bytes // self.bf16_per_token

    def wire_size(self, bf16_bytes: int) -> int:
        return self.n_tokens(bf16_bytes) * self.wire_per_token

    def register(self, backend) -> None:
        if self.backend is None:
            backend.register_buffer([self._base], [self.max_staging_bytes])
            self.backend = backend

    def _alloc(self, nbytes: int) -> int:
        if nbytes > self.max_staging_bytes:
            raise MemoryError("staging too small for one batch")
        if self._cursor + nbytes > self.max_staging_bytes:
            self._cursor = 0
        off = self._cursor
        self._cursor = off + nbytes
        return self._base + off

    # ---------------- batch-level put ----------------
    def quant_batch(self, rows_views, rows_sizes):
        """rows_views: per key, list of bf16 [n, dkv] segment views.
        Returns (q8_addrs, q8_sizes, q8_offsets): flat triple lists across
        the whole batch, each engine segment yielding payload+scale wire
        segments (addr, size, offset) in order."""
        flat = torch.cat([v for r in rows_views for v in r], dim=0)  # 1 op
        n_tot = flat.size(0)
        if flat.dtype != torch.bfloat16:
            raise TypeError("engine segments must be bf16")
        qi, qs = torch_npu.npu_dynamic_quant(flat)  # 1 op
        pay_ptr = self._alloc(n_tot * self.dkv)
        sca_ptr = self._alloc(n_tot * 4)
        po = pay_ptr - self._base
        so = sca_ptr - self._base
        self._buf[po: po + n_tot * self.dkv].view(torch.int8).copy_(qi.view(-1))
        self._buf[so: so + n_tot * 4].view(torch.float32).copy_(qs)
        addrs, sizes, offsets = [], [], []
        tok = 0
        for views, szs in zip(rows_views, rows_sizes):
            n_key = sum(self.n_tokens(s) for s in szs)
            key_tok = 0
            for sz in szs:
                n = self.n_tokens(sz)
                addrs.append(pay_ptr + (tok + key_tok) * self.dkv)
                sizes.append(n * self.dkv)
                offsets.append(key_tok * self.dkv)
                addrs.append(sca_ptr + (tok + key_tok) * 4)
                sizes.append(n * 4)
                offsets.append(n_key * self.dkv + key_tok * 4)
                key_tok += n
            tok += n_key
        return addrs, sizes, offsets

    # ---------------- batch-level get ----------------
    def plan_get_batch(self, rows_sizes):
        """Allocate one flat payload+scale staging pair for the batch.
        Returns (addrs, sizes, offsets, meta) for batch_copy_get, where
        meta = (pay_ptr, sca_ptr, [(v?, n_j)...]) is used by finish."""
        n_tot = sum(self.n_tokens(s) for r in rows_sizes for s in r)
        pay_ptr = self._alloc(n_tot * self.dkv)
        sca_ptr = self._alloc(n_tot * 4)
        addrs, sizes, offsets, meta = [], [], [], []
        tok = 0
        for szs in rows_sizes:
            n_key = sum(self.n_tokens(s) for s in szs)
            key_tok = 0
            for sz in szs:
                n = self.n_tokens(sz)
                addrs.append(pay_ptr + (tok + key_tok) * self.dkv)
                sizes.append(n * self.dkv)
                offsets.append(key_tok * self.dkv)
                addrs.append(sca_ptr + (tok + key_tok) * 4)
                sizes.append(n * 4)
                offsets.append(n_key * self.dkv + key_tok * 4)
                meta.append((tok + key_tok, n))
                key_tok += n
            tok += n_key
        return addrs, sizes, offsets, (pay_ptr, sca_ptr, meta)

    def finish_get_batch(self, rows_views, batch_meta):
        """One fused dequant over the flat payload, then foreach scatter
        back into the engine segment views."""
        pay_ptr, sca_ptr, meta = batch_meta
        po, so = pay_ptr - self._base, sca_ptr - self._base
        n_tot = sum(n for _, n in meta)
        payload = self._buf[po: po + n_tot * self.dkv].view(torch.int8).view(n_tot, self.dkv)
        scale = self._buf[so: so + n_tot * 4].view(torch.float32)
        # dtype-promotion trap (v22.3): multiply in f32, cast to bf16
        deq = (payload.to(torch.float32) * scale.unsqueeze(1)).to(torch.bfloat16)
        views = [v for r in rows_views for v in r]
        torch._foreach_copy_(views, [deq[t: t + n] for t, n in meta])
