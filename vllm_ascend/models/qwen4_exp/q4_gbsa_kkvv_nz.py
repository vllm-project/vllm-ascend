# SPDX-License-Identifier: Apache-2.0
"""R2-S2B / R1 Gate-2 Direct-ELF integration for Qwen4Exp KKVV 16-Stripe NZ GBSA (Ascend A5).

Loads the 4 standalone Direct-ELF artifacts without modifying ops-transformer:
  - elf_launch_tq.so
  - qsa_mxfp8_kv_write_kkvv_nz.elf        (qsa_mxfp8_kv_write_kernel)
  - gbsa_union_meta_kkvv.elf              (gbsa_union_meta_kernel)
  - gbsa_mxfp8_kkvv_nz_full16_tq8192_p28.elf (kern_kernel, PROGS=28)

Controlled by VLLM_ASCEND_GBSA_KKVV_NZ=1 (default 0) and Q4_R2_S2B_BUILD_DIR.
Any unsupported shape/layout or runtime error cleanly falls back to stock CANN GBSA.
"""
from __future__ import annotations
import ctypes, os, struct
from typing import Any
import torch

_DEFAULT_BUILD_DIR = "${OPT_ROOT}/r2_s2b/build"
_STATS = {"write_hits": 0, "attn_hits": 0, "fallbacks": 0, "errors": 0}
_STATE: dict[str, Any] = {}
_ORIG_HOOKS: dict[str, Any] = {}


def get_r2_s2b_stats() -> dict[str, int]:
    return dict(_STATS)


def reset_r2_s2b_stats() -> None:
    _STATS.update(write_hits=0, attn_hits=0, fallbacks=0, errors=0)


def is_kkvv_nz_enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_GBSA_KKVV_NZ", "0") == "1"


def _build_dir() -> str:
    return os.environ.get("Q4_R2_S2B_BUILD_DIR", _DEFAULT_BUILD_DIR)


def _attn_elf_name() -> str:
    return os.environ.get("Q4_R2_S2B_ATTN_ELF", "gbsa_mxfp8_kkvv_nz_full16_tq8192_p28.elf")


def _attn_progs() -> int:
    return int(os.environ.get("Q4_R2_S2B_PROGS", "28"))


def _meta_elf_name() -> str:
    return os.environ.get("Q4_R2_S2B_META_ELF", "gbsa_union_meta_kkvv.elf")


def _direct_kscale() -> bool:
    return os.environ.get("Q4_R2_S2B_DIRECT_KSCALE", "0") == "1"


def _write_elf_name() -> str:
    return os.environ.get("Q4_R2_S2B_WRITE_ELF", "qsa_mxfp8_kv_write_kkvv_nz.elf")


def _dual_write_enabled() -> bool:
    return os.environ.get("Q4_R2_S2B_DUAL_WRITE", "0") == "1"


_SHADOW_SLAB_CACHE: dict[int, torch.Tensor] = {}
_WRITE_KEEPALIVE: list[object] = [None] * 4
_WRITE_KA_IDX: int = 0


def _shadow_slab_enabled() -> bool:
    return os.environ.get("Q4_R2_S2B_SHADOW_SLAB", "0") == "1"


def _get_shadow_slab(kv_cache: tuple[torch.Tensor, ...]) -> torch.Tensor:
    key = int(kv_cache[0].data_ptr())
    slab = _SHADOW_SLAB_CACHE.get(key)
    if slab is None:
        num_pages = int(kv_cache[0].shape[0])
        slab = torch.empty((num_pages, 2, 32, 2048), dtype=torch.uint8, device=kv_cache[0].device)
        _SHADOW_SLAB_CACHE[key] = slab
    return slab


def _ensure_loaded() -> dict[str, Any] | None:
    if _STATE.get("ready"):
        return _STATE
    if _STATE.get("failed"):
        return None
    bdir = _build_dir()
    so_path = os.path.join(bdir, "elf_launch_tq.so")
    if not os.path.isfile(so_path):
        _STATE["failed"] = True
        return None
    try:
        lib = ctypes.CDLL(so_path)
        vp = ctypes.c_void_p
        lib.qsa_tq_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(vp), ctypes.POINTER(vp)]
        lib.qsa_tq_load.restype = ctypes.c_int32
        lib.qsa_tq_launch.argtypes = [vp, ctypes.c_uint32, vp, ctypes.c_size_t, ctypes.c_char_p]
        lib.qsa_tq_launch.restype = ctypes.c_int32
        lib.qsa_tq_unload.argtypes, lib.qsa_tq_unload.restype = [vp], ctypes.c_int32

        def load_one(fname: str, entry: str):
            ep = os.path.join(bdir, fname)
            bh, fh = vp(0), vp(0)
            rc = lib.qsa_tq_load(ep.encode(), entry.encode(), ctypes.byref(bh), ctypes.byref(fh))
            if rc != 0:
                raise RuntimeError(f"qsa_tq_load failed rc={rc} for {ep}:{entry}")
            return bh, fh

        _we = _write_elf_name()
        bw, fw = load_one(_we, "qsa_mxfp8_kv_write_kernel")
        try:
            bwd, fw_dual = load_one(_we, "qsa_mxfp8_kv_write_dual_kernel")
        except Exception:
            bwd, fw_dual = None, None
        _me = _meta_elf_name()
        bm, fm = load_one(_me, "gbsa_union_meta_kernel")
        bm2, fm_pack = load_one(_me, "gbsa_kkvv_pack_meta_kernel")
        ba, fa = load_one(_attn_elf_name(), "kern_kernel")
        _STATE.update(ready=True, lib=lib, bw=bw, fw=fw, bwd=bwd, fw_dual=fw_dual, bm=bm, fm=fm, bm2=bm2, fm_pack=fm_pack, ba=ba, fa=fa)
        _STATE.setdefault("prep", _default_prep)
        return _STATE
    except Exception:
        _STATE["failed"] = True
        _STATS["errors"] += 1
        return None


def pack_attn_host_args(
    ksg: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor, ntiles_t: torch.Tensor,
    out: torch.Tensor, pieces: torch.Tensor, pcnt: torch.Tensor, q2: torch.Tensor,
    qsg: torch.Tensor, qstart: torch.Tensor, vscale: torch.Tensor,
) -> bytes:
    """Pack 11 pointers in exact TileLang alphabetical ABI order for kern_kernel."""
    if "_f16" in _attn_elf_name():
        ptrs = [t.data_ptr() for t in (ksg, kv, mask, ntiles_t, out, pieces, q2, qsg, qstart, vscale)]
        return struct.pack("<10Q", *ptrs)
    ptrs = [t.data_ptr() for t in (ksg, kv, mask, ntiles_t, out, pieces, pcnt, q2, qsg, qstart, vscale)]
    return struct.pack("<11Q", *ptrs)


def launch_write_kkvv_nz(
    key: torch.Tensor, value: torch.Tensor, v_recip: torch.Tensor,
    kv_cache: tuple[torch.Tensor, ...], slot_mapping: torch.Tensor,
) -> bool:
    """Direct-ELF fused MXFP8 KV write. Returns False to fall back to stock update."""
    if not is_kkvv_nz_enabled():
        return False
    st = _ensure_loaded()
    if st is None or key.ndim != 3 or value.ndim != 3 or key.shape[-1] != 256:
        _STATS["fallbacks"] += 1
        return False
    global _WRITE_KA_IDX
    if kv_cache[0].dtype != torch.float8_e4m3fn:
        _STATS["fallbacks"] += 1
        return False
    key_c = key.contiguous()
    val_c = value.contiguous()
    vrec_c = v_recip.contiguous()
    slot_c = slot_mapping.reshape(-1).contiguous()
    num_tokens = min(int(key_c.shape[0]), int(slot_c.numel()))
    if num_tokens == 0:
        return True
    _WRITE_KEEPALIVE[_WRITE_KA_IDX & 3] = (key_c, val_c, vrec_c, slot_c)
    _WRITE_KA_IDX += 1
    if _dual_write_enabled() and st.get("fw_dual") is not None and len(kv_cache) >= 3:
        k_cache, v_cache, s_cache = kv_cache[0], kv_cache[1], kv_cache[2]
        is_hnd = 1 if (k_cache.ndim == 4 and k_cache.shape[1] == key_c.shape[1]) else 0
        if is_hnd != 1 or int(vrec_c.numel()) != 512:
            _STATS["fallbacks"] += 1
            return False
        shadow = _get_shadow_slab(kv_cache)
        shadow_stride = shadow.stride(0) * shadow.element_size()
        if shadow_stride != 131072:
            _STATS["fallbacks"] += 1
            return False
        capacity = int(k_cache.shape[0]) * 128
        slots_i64 = 2 if slot_c.dtype == torch.int64 else 0
        kv_fp16 = 4 if key_c.dtype == torch.float16 else 0
        v_dt = (0 if vrec_c.dtype == torch.bfloat16 else (1 if vrec_c.dtype == torch.float16 else 2)) << 3
        flags = is_hnd | slots_i64 | kv_fp16 | v_dt | 64
        args = struct.pack(
            "<8Q7Q",
            key_c.data_ptr(), val_c.data_ptr(), vrec_c.data_ptr(),
            k_cache.data_ptr(), v_cache.data_ptr(), s_cache.data_ptr(), shadow.data_ptr(),
            slot_c.data_ptr(),
            num_tokens, capacity,
            k_cache.stride(0) * k_cache.element_size(),
            v_cache.stride(0) * v_cache.element_size(),
            s_cache.stride(0) * s_cache.element_size(),
            shadow_stride,
            flags,
        )
        rc = st["lib"].qsa_tq_launch(st["fw_dual"], 32, ctypes.c_char_p(args), len(args), b"QsaMxfp8KvWriteDual")
        if rc != 0:
            _STATS["errors"] += 1
            _STATS["fallbacks"] += 1
            return False
        _STATS["write_hits"] += 1
        return True
    kv_slab = _get_shadow_slab(kv_cache) if (_shadow_slab_enabled() or _dual_write_enabled()) else kv_cache[0]
    k_stride = kv_slab.stride(0) * kv_slab.element_size()
    if not _shadow_slab_enabled():
        v_delta = kv_cache[1].data_ptr() - kv_slab.data_ptr()
        if k_stride != 131072 or v_delta != 65536:
            _STATS["fallbacks"] += 1
            return False
    elif k_stride != 131072:
        _STATS["fallbacks"] += 1
        return False
    k_cache, v_cache, s_cache = kv_slab, kv_slab, kv_cache[2]
    capacity = int(kv_slab.shape[0]) * 128
    is_hnd = 1 if (k_cache.ndim == 4 and k_cache.shape[1] == key.shape[1]) else 0
    slots_i64 = 2 if slot_mapping.dtype == torch.int64 else 0
    kv_fp16 = 4 if key.dtype == torch.float16 else 0
    v_dt = (0 if v_recip.dtype == torch.bfloat16 else (1 if v_recip.dtype == torch.float16 else 2)) << 3
    flags = 32 | is_hnd | slots_i64 | kv_fp16 | v_dt
    # key_c/val_c/vrec_c/slot_c already bound & kept alive above
    args = struct.pack(
        "<7Q6Q",
        key_c.data_ptr(), val_c.data_ptr(), vrec_c.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), s_cache.data_ptr(), slot_c.data_ptr(),
        num_tokens, capacity,
        k_cache.stride(0) * k_cache.element_size(),
        v_cache.stride(0) * v_cache.element_size(),
        s_cache.stride(0) * s_cache.element_size(),
        flags,
    )
    rc = st["lib"].qsa_tq_launch(st["fw"], 32, ctypes.c_char_p(args), len(args), b"QsaMxfp8KvWrite")
    if rc != 0:
        _STATS["errors"] += 1
        _STATS["fallbacks"] += 1
        return False
    _STATS["write_hits"] += 1
    return True


def launch_attn_kkvv_nz(
    ksg: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor, ntiles_t: torch.Tensor,
    out: torch.Tensor, pieces: torch.Tensor, pcnt: torch.Tensor, q2: torch.Tensor,
    qsg: torch.Tensor, qstart: torch.Tensor, vscale: torch.Tensor,
) -> bool:
    """Direct-ELF full16 KKVV 16-Stripe NZ Attention launch (PROGS=28 default)."""
    if not is_kkvv_nz_enabled():
        return False
    st = _ensure_loaded()
    if st is None:
        _STATS["fallbacks"] += 1
        return False
    args = pack_attn_host_args(ksg, kv, mask, ntiles_t, out, pieces, pcnt, q2, qsg, qstart, vscale)
    rc = st["lib"].qsa_tq_launch(st["fa"], _attn_progs(), ctypes.c_char_p(args), len(args), b"GbsaKkvvNz")
    if rc != 0:
        _STATS["errors"] += 1
        _STATS["fallbacks"] += 1
        return False
    _STATS["attn_hits"] += 1
    return True


def try_run_qsa_kkvv_nz(
    query: torch.Tensor, kv_cache: tuple[torch.Tensor, ...], compact_indices: torch.Tensor,
    block_table: torch.Tensor, token_to_req: torch.Tensor, logical_positions: torch.Tensor,
    seq_lens: torch.Tensor, output: torch.Tensor, v_scale: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
) -> bool:
    """Gate-2 prefill entry hook for AscendQSAImpl._dispatch_qsa.

    Returns True when handled by KKVV-NZ Direct-ELF pipeline; returns False for clean fallback
    (e.g. decode, KV <= 16K when bucketed, or pre-packed KKVV-NZ slab not yet enabled).
    """
    if not is_kkvv_nz_enabled():
        return False
    if query.ndim != 3 or query.shape[0] != 8192 or query.shape[1] != 16 or query.shape[2] != 256:
        _STATS["fallbacks"] += 1
        return False
    # Bucket guard: default activate for KV > 16K (or override via Q4_R2_S2B_MIN_KV)
    min_kv = int(os.environ.get("Q4_R2_S2B_MIN_KV", "16384"))
    if seq_lens is None or int(seq_lens.shape[0]) != 1:
        _STATS["fallbacks"] += 1
        return False
    _max_sl = int(seq_lens.max().item())
    if _max_sl <= min_kv or _max_sl > 131072:
        _STATS["fallbacks"] += 1
        return False
    # Requires unified KKVV-NZ slab + device PIECES/KSG/MASK provider registered on _STATE["prep"]
    prep = _STATE.get("prep")
    if prep is None or _ensure_loaded() is None:
        _STATS["fallbacks"] += 1
        return False
    tensors = prep(query, kv_cache, compact_indices, block_table, token_to_req, logical_positions, seq_lens, output, v_scale, q_scale)
    if tensors is None:
        _STATS["fallbacks"] += 1
        return False
    return launch_attn_kkvv_nz(*tensors)


def install_r2_s2b_kkvv_nz(qsa_impl_cls: type) -> bool:
    """Hot-swap AscendQSAImpl write & prefill hooks (idempotent)."""
    if "do_kv_cache_update" in _ORIG_HOOKS:
        return True
    orig_write = qsa_impl_cls.do_kv_cache_update
    _ORIG_HOOKS["do_kv_cache_update"] = orig_write

    def _wrapped_write(self, layer, key, value, kv_cache, slot_mapping):
        if is_kkvv_nz_enabled() and hasattr(layer, "v_cache_scale_reciprocal"):
            if launch_write_kkvv_nz(key, value, layer.v_cache_scale_reciprocal, kv_cache, slot_mapping):
                return
        return orig_write(self, layer, key, value, kv_cache, slot_mapping)

    qsa_impl_cls.do_kv_cache_update = _wrapped_write
    return True


def uninstall_r2_s2b_kkvv_nz(qsa_impl_cls: type) -> bool:
    if "do_kv_cache_update" not in _ORIG_HOOKS:
        return False
    qsa_impl_cls.do_kv_cache_update = _ORIG_HOOKS.pop("do_kv_cache_update")
    return True

_WS_CACHE: dict[tuple[int, int, int, str], dict[str, torch.Tensor]] = {}
_VSCALE_CACHE: dict[tuple[int, tuple[int, ...], str], torch.Tensor] = {}


def _maxtiles() -> int:
    return int(os.environ.get("Q4_R2_S2B_MAXTILES", "24"))


def _decode_v_scale(v_scale: torch.Tensor) -> torch.Tensor:
    """Convert static uint8 E8M0 v_cache_scale -> FP32 once and cache by data_ptr."""
    if v_scale.dtype == torch.float32:
        return v_scale.contiguous()
    key = (int(v_scale.data_ptr()), tuple(v_scale.shape), str(v_scale.device))
    cached = _VSCALE_CACHE.get(key)
    if cached is not None:
        return cached
    raw_u8 = v_scale.view(torch.uint8)
    decoded = torch.pow(2.0, raw_u8.float() - 127.0).contiguous()
    _VSCALE_CACHE[key] = decoded
    return decoded


def _get_meta_ws(ng: int, tq: int, maxtiles: int, device: torch.device) -> dict[str, torch.Tensor]:
    key = (ng, tq, maxtiles, str(device))
    ws = _WS_CACHE.get(key)
    if ws is not None:
        return ws
    u_cap, g_sz, hkv = maxtiles * 32, 4, 2
    maxtok = maxtiles * 128
    ws = dict(
        union_idx=torch.empty((ng, u_cap), dtype=torch.int32, device=device),
        union_cnt=torch.empty((ng,), dtype=torch.int32, device=device),
        exact_mask=torch.empty((ng, u_cap, 4), dtype=torch.int32, device=device),
        row_vis=torch.empty((tq,), dtype=torch.int32, device=device),
        g_row0=torch.empty((ng,), dtype=torch.int32, device=device),
        g_qcnt=torch.empty((ng,), dtype=torch.int32, device=device),
        g_req=torch.empty((ng,), dtype=torch.int32, device=device),
        pieces=torch.empty((ng, 2, maxtiles, 16), dtype=torch.int64, device=device),
        pcnt=torch.empty((ng, 2, maxtiles), dtype=torch.int32, device=device),
        ksg=torch.empty((ng, hkv, maxtok, 8), dtype=torch.uint8, device=device).view(torch.uint16),
        mask=torch.empty((ng, g_sz, maxtok), dtype=torch.bfloat16, device=device),
        qsg=torch.empty((ng, hkv, g_sz * 8, 8), dtype=torch.uint8, device=device).view(torch.uint16),
        ntiles_t=torch.empty((ng,), dtype=torch.int32, device=device),
        qstart=torch.empty((ng,), dtype=torch.int32, device=device),
    )
    _WS_CACHE[key] = ws
    return ws


def _default_prep(
    query: torch.Tensor, kv_cache: tuple[torch.Tensor, ...], compact_indices: torch.Tensor,
    block_table: torch.Tensor, token_to_req: torch.Tensor, logical_positions: torch.Tensor,
    seq_lens: torch.Tensor, output: torch.Tensor, v_scale: torch.Tensor | None,
    q_scale: torch.Tensor | None = None,
):
    import torch_npu
    st = _ensure_loaded()
    if st is None or v_scale is None or len(kv_cache) < 3:
        return None
    tq = int(query.shape[0])
    g_sz, hkv, d = 4, 2, 256
    if tq != 8192:
        return None
    maxtiles = _maxtiles()
    ng, u_cap = tq // g_sz, maxtiles * 32
    ws = _get_meta_ws(ng, tq, maxtiles, query.device)
    compact = compact_indices.contiguous()
    pos = logical_positions.contiguous()
    ttr = token_to_req.to(torch.int32).contiguous()
    sl = seq_lens.to(torch.int32).contiguous()
    bt = block_table.to(torch.int32).contiguous()
    kv_slab = _get_shadow_slab(kv_cache) if _shadow_slab_enabled() else kv_cache[0]
    k_scale = kv_cache[2]
    b_cnt = int(sl.shape[0])
    pos_i64 = 1 if pos.dtype == torch.int64 else 0

    # Reuse upstream quantized query/q_scale if already provided; else quantize once
    if q_scale is not None and query.dtype == torch.float8_e4m3fn:
        q2 = query.reshape(tq * 16, d).contiguous()
        q_sc_u8 = q_scale.view(torch.uint8).contiguous()
    else:
        q_fp8, q_sc = torch_npu.npu_dynamic_mx_quant(query.contiguous(), dst_type=torch.float8_e4m3fn)
        q2 = q_fp8.reshape(tq * 16, d).contiguous()
        q_sc_u8 = q_sc.view(torch.uint8).contiguous()

    m1 = struct.pack(
        "<11Q9I", compact.data_ptr(), pos.data_ptr(), ttr.data_ptr(), sl.data_ptr(),
        ws["union_idx"].data_ptr(), ws["union_cnt"].data_ptr(), ws["exact_mask"].data_ptr(),
        ws["row_vis"].data_ptr(), ws["g_row0"].data_ptr(), ws["g_qcnt"].data_ptr(), ws["g_req"].data_ptr(),
        tq, b_cnt, ng, u_cap, g_sz, int(compact.shape[1]), min(512, int(compact.shape[1]) - 3), pos_i64, 0,
    )
    if st["lib"].qsa_tq_launch(st["fm"], 56, ctypes.c_char_p(m1), len(m1), b"Stage2AUnionMeta") != 0:
        return None
    s_stride = k_scale.stride(0) * k_scale.element_size()
    # Stage2B v7b clean <12Q7I ABI + standalone fused Triton q4_qsg_pack.py (12.85 us/call!)
    m2 = struct.pack(
        "<12Q7I", ws["union_idx"].data_ptr(), ws["union_cnt"].data_ptr(), ws["exact_mask"].data_ptr(),
        ws["g_req"].data_ptr(), bt.data_ptr(), k_scale.data_ptr(),
        ws["pieces"].data_ptr(), ws["pcnt"].data_ptr(), ws["ksg"].data_ptr(),
        ws["mask"].data_ptr(), ws["ntiles_t"].data_ptr(), ws["qstart"].data_ptr(),
        ng, u_cap, maxtiles, g_sz, hkv, int(bt.shape[1]), s_stride,
    )
    _qsg_mod = _STATE.get("qsg_mod")
    if _qsg_mod is None:
        import importlib.util as _ilu_q
        _sp_q = _ilu_q.spec_from_file_location("_q4_qsg_pack", "${OPT_ROOT}/r2_s2b/q4_qsg_pack.py")
        _qsg_mod = _ilu_q.module_from_spec(_sp_q)
        _sp_q.loader.exec_module(_qsg_mod)
        _STATE["qsg_mod"] = _qsg_mod
    _qsg_mod.pack_qsg_fused(q_sc_u8, ws["qsg"])
    if st["lib"].qsa_tq_launch(st["fm_pack"], 56, ctypes.c_char_p(m2), len(m2), b"Stage2BPackKkvv") != 0:
        return None
    vs = _decode_v_scale(v_scale)
    if _direct_kscale():
        if s_stride != hkv * 1024:
            return None
        ks_arg = k_scale.view(torch.uint16)
    else:
        ks_arg = ws["ksg"]
    return (ks_arg, kv_slab, ws["mask"], ws["ntiles_t"], output.reshape(tq * 16, d),
            ws["pieces"], ws["pcnt"], q2, ws["qsg"], ws["qstart"], vs)
