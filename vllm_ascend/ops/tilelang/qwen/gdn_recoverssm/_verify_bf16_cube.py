# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Generate the Cube projection and Vector recurrence used by BF16 model Verify."""

from hashlib import sha256

import tilelang
from tilelang import language as T

from ._verify_bf16_epilogues import (
    NORM_BINDINGS,
    NORM_BUFFERS,
    NORM_FP32_BINDINGS,
    NORM_INIT,
    norm_apply,
)


def build_pipeline(
    pages,
    state_stride,
    replay_stride,
    value_stride,
    *,
    depth=2,
    prefetch_state=False,
    norm_eps=None,
    norm_activation="sigmoid",
    norm_weight_fp32=False,
    platform="A3",
):
    fused_norm = norm_eps is not None
    norm_weight_dtype = "float32" if norm_weight_fp32 else "bfloat16"
    state_buffers = 2 if prefetch_state else 1
    page_rows = state_stride // 128

    arrays = [
        ("proj", "float", 8 * 256),
        ("gram", "float", 16 * 16),
        ("gates", "float", 48),
        ("keys", "bfloat16_t", 4 * 128),
        ("values_bf16", "bfloat16_t", 4 * 256),
        ("values", "float", 4 * 256),
        ("outputs", "bfloat16_t", 4 * 256),
        ("records", "float", 2 * 4 * 264),
        ("pred", "float", 128),
        ("result", "float", 128),
    ]
    if fused_norm:
        arrays.extend(NORM_BUFFERS)
    offset, buffers = 0, []
    for name, dtype, elements in arrays:
        buffers.append(f"auto {name} = ascend_ub.GetWithOffset<{dtype}>({elements},{offset});")
        offset += elements * (2 if dtype == "bfloat16_t" else 4)
    assert offset < 196352

    source = _EPILOGUE
    for k, v in {
        "BUFFERS": "\n".join(buffers),
        "PAGES": pages,
        "VALUE": value_stride,
        "REPLAY": replay_stride,
        "DEPTH": depth,
        "NORM_BINDINGS": (NORM_FP32_BINDINGS if norm_weight_fp32 else NORM_BINDINGS) if fused_norm else "",
        "NORM_INIT": NORM_INIT if fused_norm else "",
        "NORM_APPLY": norm_apply(norm_activation) + "\nSYNC(V_MTE3);" if fused_norm else "",
        "NORM_EPS": norm_eps.hex() + "f" if fused_norm else "0.0f",
        "MODEL_FULL_WINDOW": _model_full_window_source(),
    }.items():
        source = source.replace(f"@{k}@", str(v))

    @T.prim_func
    def gdn_cube_pipe(
        state: T.Tensor((pages * page_rows, 128), "bfloat16"),
        slots: T.Tensor((1,), "int32"),
        packed: T.Tensor((1,), "bfloat16"),
        gate: T.Tensor((1,), "float32"),
        yws: T.Tensor((24 * depth, 16, 384), "float32"),
        gws: T.Tensor((24 * depth, 16, 16), "float32"),
        v: T.Tensor((1,), "bfloat16"),
        replay: T.Tensor((1,), "float32"),
        output: T.Tensor((1,), "bfloat16"),
        norm_z_raw: T.Tensor((1,), "bfloat16"),
        norm_w_raw: T.Tensor((128,), norm_weight_dtype),
    ):
        with T.Kernel(24, is_npu=True) as (core, sub):
            with T.Scope("C"):
                state_l1 = T.alloc_L1((state_buffers, 384, 128), "bfloat16")
                qk_l1 = T.alloc_L1((16, 128), "bfloat16")
                projection_l0 = T.alloc_L0C((16, 384), "float32")
                gram_l0 = T.alloc_L0C((16, 16), "float32")
                active_jobs = slots[0] * 8
                active_waves = (active_jobs + 23) // 24
                if active_jobs > 0:
                    # Clear the physical NZ tile once. Per-wave ND->NZ copy only writes the first 8 rows.
                    T._src_code("AscendC::InitConstValue(qk_l1[0], {1, 128, 0, bfloat16_t(0)});")
                    T._src_code("AscendC::PipeBarrier<PIPE_MTE2>();")
                # Only cores with a first-wave job may read its request metadata.
                core_row = core // 8
                core_head = core % 8
                head_start = core_head * 384
                if prefetch_state and core < active_jobs:
                    raw = slots[(1 + core_row) * 4]
                    base = slots[(1 + core_row) * 4 + 1]
                    start = base + head_start
                    if raw > 0 and raw < pages:
                        T.copy(state[start : start + 384, 0:128], state_l1[0, 0:384, 0:128])
                for wave in T.serial(0, active_waves):
                    job = wave * 24 + core
                    if job < active_jobs:
                        row = job // 8
                        raw = slots[(1 + row) * 4]
                        active = raw > 0 and raw < pages
                        if active:
                            if not prefetch_state:
                                base = slots[(1 + row) * 4 + 1]
                                start = base + (job % 8) * 384
                                T.copy(state[start : start + 384, 0:128], state_l1[0, 0:384, 0:128])
                            # The generic partial copy repeats full-tile clear on each wave.
                            T._src_code(
                                "tl::ascend::copy_gm_to_l1<bfloat16_t, 16, 128>"
                                "(qk_l1[0], packed[(wave * 24 + core) * 1024], 128, 8, 128, false);"
                            )
                        T.set_flag("MTE2", "MTE1", 1)
                        T.wait_flag("MTE2", "MTE1", 1)
                        if prefetch_state and job + 24 < active_jobs:
                            next_row = row + 3
                            next_raw = slots[(1 + next_row) * 4]
                            next_base = slots[(1 + next_row) * 4 + 1]
                            next_start = next_base + (job % 8) * 384
                            if next_raw > 0 and next_raw < pages:
                                T.copy(
                                    state[next_start : next_start + 384, 0:128],
                                    state_l1[(wave + 1) % state_buffers, 0:384, 0:128],
                                )
                        if active:
                            T.gemm_v0(
                                qk_l1,
                                state_l1[wave % state_buffers, 0:384, 0:128],
                                projection_l0,
                                transpose_B=True,
                                init=True,
                                kL0Size=32,
                            )
                            T.gemm_v0(
                                qk_l1,
                                qk_l1,
                                gram_l0,
                                transpose_B=True,
                                init=True,
                                kL0Size=128,
                            )
                            T.set_flag("M", "FIX", 2)
                            T.wait_flag("M", "FIX", 2)
                        if wave >= depth:
                            T.wait_cross_flag(6)
                        if active:
                            workspace = core * depth + wave % depth
                            T.copy(
                                projection_l0[0:16, 0:384],
                                yws[workspace, 0:16, 0:384],
                            )
                            T.copy(gram_l0, gws[workspace, 0:16, 0:16])
                        # Empty jobs still complete the same ready/free handshake.
                        T.set_cross_flag("FIX", 5)
                        T.barrier_all()
                for tail in T.serial(depth):
                    if core + 24 * tail < active_jobs:
                        T.wait_cross_flag(6)
                T._src_code("AscendC::PipeBarrier<PIPE_ALL>();")
            with T.Scope("V"):
                T._src_code(source)

    source_id = sha256(
        f"{pages=}\n{state_stride=}\n{replay_stride=}\n{value_stride=}\n"
        f"{depth=}\n{prefetch_state=}\n{norm_eps=}\n{norm_activation=}\n"
        f"{norm_weight_fp32=}\n{source}".encode()
    ).hexdigest()[:20]
    return tilelang.compile(
        gdn_cube_pipe.with_attr("global_symbol", f"gdn_cube_pipe_{source_id}"),
        target="ascendc",
        platform=platform,
    )


def _model_full_window_source():
    """Unroll the four-step model path and share raw Gram loads across heads."""
    lines = []
    for t in range(4):
        lines.extend(
            (
                f"const float kn{t}=gates.GetValue({32 + t}), qn{t}=gates.GetValue({36 + t});",
                f"const float self_qk{t}=gram.GetValue({t * 16 + t + 4});",
            )
        )
        for j in range(t):
            lines.append(f"const float kk{j}{t}=gram.GetValue({j * 16 + t});")
            lines.append(f"const float qk{j}{t}=gram.GetValue({j * 16 + t + 4});")
    lines.extend(("for (int h=0; h<owned; ++h) {", "const int lane=first+h;"))
    for t in range(4):
        lines.extend(
            (
                f"const float d{t}=gates.GetValue({t * 4}+lane), beta{t}=gates.GetValue({16 + t * 4}+lane);",
                f"records.SetValue(h*1056+{t * 264 + 256},d{t});",
            )
        )
    lines.extend(
        (
            "SYNC(S_V);",
            "const float d12=d1*d2, d23=d2*d3, d123=d12*d3;",
            "float prefix=1.0f;",
        )
    )
    decay_products = {(0, 2): "d12", (0, 3): "d123", (1, 3): "d23"}
    for t in range(4):
        lines.extend(
            (
                f"prefix*=d{t};",
                f"Muls(pred,proj[{t}*width+h*128],prefix*kn{t},128);",
                f"Muls(result,proj[{t + 4}*width+h*128],prefix*qn{t},128);",
                "BV();",
            )
        )
        for j in range(t):
            weight = decay_products.get((j, t), f"d{t}")
            lines.extend(
                (
                    f"ACCUM(pred,c{j},{weight}*kk{j}{t}*kn{j}*kn{t});",
                    f"ACCUM(result,c{j},{weight}*qk{j}{t}*kn{j}*qn{t}); BV();",
                )
            )
        lines.extend(
            (
                f"auto c{t}=records[h*1056+{t * 264}];",
                f"Sub(c{t},values[{t}*width+h*128],pred,128); BV();",
                f"Muls(c{t},c{t},beta{t},128); BV();",
                f"ACCUM(result,c{t},self_qk{t}*kn{t}*qn{t}); BV();",
                "Muls(result,result,0x1.6a09e6p-4f,128); BV();",
                f"Cast(outputs[{t}*width+h*128],result,RoundMode::CAST_RINT,128);",
                f"Cast(c{t}[128],keys[{t * 128}],RoundMode::CAST_NONE,128);",
                f"BV(); Muls(c{t}[128],c{t}[128],kn{t},128); BV();",
            )
        )
    lines.append("}")
    return "\n".join(lines)


_EPILOGUE = r"""
{
using namespace AscendC;
@BUFFERS@
GlobalTensor<float> pg, gg, ag, rg;
GlobalTensor<bfloat16_t> kg, vg, og;
GlobalTensor<int32_t> sg;
pg.SetGlobalBuffer((__gm__ float*)yws_handle);
gg.SetGlobalBuffer((__gm__ float*)gws_handle);
ag.SetGlobalBuffer((__gm__ float*)gate_handle);
rg.SetGlobalBuffer((__gm__ float*)replay_handle);
kg.SetGlobalBuffer((__gm__ bfloat16_t*)packed_handle);
vg.SetGlobalBuffer((__gm__ bfloat16_t*)v_handle);
og.SetGlobalBuffer((__gm__ bfloat16_t*)output_handle);
sg.SetGlobalBuffer((__gm__ int32_t*)slots_handle);
#define G2U(dst,src,n,width,stride,Tp) do { \
  DataCopyExtParams p={uint16_t(n),uint32_t((width)*sizeof(Tp)),uint32_t(((stride)-(width))*sizeof(Tp)),0,0}; \
  DataCopyPadExtParams<Tp> pad={false,0,0,0}; DataCopyPad((dst),(src),p,pad); } while(0)
#define U2G(dst,buf,n,width,stride,Tp) do { \
  DataCopyExtParams p={uint16_t(n),uint32_t((width)*sizeof(Tp)),0,uint32_t(((stride)-(width))*sizeof(Tp)),0}; \
  DataCopyPad((dst),(buf),p); } while(0)
#define SYNC(event) do { SetFlag<HardEvent::event>(0); WaitFlag<HardEvent::event>(0); } while(0)
#define BV() PipeBarrier<PIPE_V>()
#define ACCUM(dst,src,scale) do { Axpy(dst,src,scale,128); } while(0)
const int group = GetBlockIdx() / 2;
const int sid = GetSubBlockIdx();
const int active_jobs = sg.GetValue(0)*8;
@NORM_BINDINGS@
@NORM_INIT@
for (int wave=0, job=group; job<active_jobs; ++wave,job+=24) {
    const int part=sid ^ (wave & 1), first=part*2, owned=2-part, width=owned*128;
    const int row=job/8, head=job%8*3+first;
    const int m_off=(1+row)*4;
    const int page=sg.GetValue(m_off), begin=sg.GetValue(m_off+2), end=sg.GetValue(m_off+3);
    const bool valid=true;
    const bool active=valid && page>0 && page<@PAGES@;
    if (active) {
        G2U(gates,ag[job*48],1,48,48,float);
        G2U(keys,kg[job*1024],1,(end-begin)*128,(end-begin)*128,bfloat16_t);
        G2U(values_bf16,vg[begin*@VALUE@+head*128],end-begin,width,@VALUE@,bfloat16_t);
    }
    CrossCoreWaitFlag(5);
    if (active) {
        const int ws=group*@DEPTH@+wave%@DEPTH@;
        G2U(proj,pg[ws*6144+first*128],8,width,384,float);
        G2U(gram,gg[ws*256],1,256,256,float);
    }
    CrossCoreSetFlag<2,PIPE_MTE2>(6);
    if (!valid) continue;
    const int count=end-begin;
    if (active) {
        SYNC(MTE2_S);
        SYNC(S_V);
        Cast(values,values_bf16,RoundMode::CAST_NONE,count*width);
        if (count == 4) {
@MODEL_FULL_WINDOW@
        } else {
        float kn[4], qn[4]; for (int t=0; t<count; ++t) {kn[t]=gates.GetValue(32+t); qn[t]=gates.GetValue(36+t); }
        for (int h=0;h<owned;++h) {
            const int lane=first+h;
            float decay[4],beta[4];
            for (int t=0;t<count;++t) {
                decay[t]=gates.GetValue(t*4+lane); beta[t]=gates.GetValue(16+t*4+lane);
                records.SetValue(h*1056+t*264+256,decay[t]);
            }
            SYNC(S_V);
            float prefix=1.0f;
            for (int t=0;t<count;++t) {
                prefix*=decay[t];
                Muls(pred,proj[t*width+h*128],prefix * kn[t],128);
                Muls(result,proj[(t+4)*width+h*128],prefix * qn[t],128);
                BV();
                for (int j=0;j<t;++j) {
                    float weight=1.0f;
                    for (int k=j+1;k<=t;++k) weight*=decay[k];
                    const auto previous=records[h*1056+j*264];
                    ACCUM(pred,previous,weight*gram.GetValue(j*16+t) * kn[j] * kn[t]);
                    ACCUM(result,previous,weight*gram.GetValue(j*16+t+4) * kn[j] * qn[t]); BV();
                }
                auto c=records[h*1056+t*264];
                Sub(c,values[t*width+h*128],pred,128); BV();
                Muls(c,c,beta[t],128); BV();
                ACCUM(result,c,gram.GetValue(t*16+t+4) * kn[t] * qn[t]); BV();
                Muls(result,result,0x1.6a09e6p-4f,128); BV();
                Cast(outputs[t*width+h*128],result,RoundMode::CAST_RINT,128);
                Cast(c[128],keys[t*128],RoundMode::CAST_NONE,128);
                BV(); Muls(c[128],c[128],kn[t],128);
                BV();
            }
        }
        }
        PipeBarrier<PIPE_ALL>();
        if (count == 4) { U2G(rg[int64_t(page)*@REPLAY@LL+head*1028],records,owned*4,257,257,float); } else {
        for (int h=0;h<owned;++h) {
            U2G(rg[int64_t(page)*@REPLAY@LL+(head+h)*1028],records[h*1056],count,257,257,float);
        }
        }
    } else {
        Duplicate(outputs,bfloat16_t(0),count*width); BV(); SYNC(V_MTE3);
    }
    @NORM_APPLY@
    U2G(og[(begin*24+head)*128],outputs,count,width,3072,bfloat16_t);
    PipeBarrier<PIPE_ALL>();
}
PipeBarrier<PIPE_ALL>();
#undef G2U
#undef U2G
#undef SYNC
#undef BV
#undef ACCUM
}
"""
