"""CPU 回归：布局/接口/流水约束和 profile 解析；不代替 CCE 编译或 NPU 验证。"""
import json
import re
from pathlib import Path
import unittest
import os
import shlex
import subprocess
import tempfile
from unittest.mock import patch
from copy_sfa_profile import records
from analyze_remote_offload_msprof import Task

ROOT=Path(__file__).resolve().parents[1]
KERNEL=ROOT/"csrc/src/sparse_tail_attention_mtp_c8/op_kernel/a5_qsfa_mtp/arch35"


class CopySfaContractTest(unittest.TestCase):
    def test_index_updates_use_kernel_boundary_not_per_record_dcci(self):
        route=(ROOT/"csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_routes.h").read_text()
        self.assertNotIn("ctx_->owners",route)
        index=(ROOT/"csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_mirror_aic.h").read_text()
        self.assertNotIn("Sort32",index)
        self.assertNotIn("DataCopy",index)
        self.assertIn("(end_-cursor_+remainingTiles-1)/remainingTiles",index)
        # 只轮询 completion；header 首次读取在成功分支，不能提前读入旧缓存。
        self.assertEqual(route.count("RefreshCompletion(completion_)"),2)
        # 新增的非阻塞探测仍只刷新 completion，不提前读取 reply/header。
        self.assertIn("RefreshCompletion(completion_)",index)
        wait=route.split("inline void Wait() {",1)[1].split("inline void LoadPlan()",1)[0]
        gate=wait.index("==gen_) break")
        self.assertNotIn("reply_",wait[:gate])
        self.assertLess(gate,wait.index("h->generation"))
        self.assertLess(gate,wait.index("offsets[b_%16]"))
        self.assertIn("__gm__ const volatile remote_du::Response*",wait)
        self.assertIn("__gm__ const volatile uint32_t*",wait)

    def test_routes_do_not_use_tensor_min_for_scalar_bounds(self):
        route=(ROOT/"csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_routes.h").read_text()
        # copy_sfa 命名空间没有原 SFA 的标量 Min helper；AscendC::Min 是向量接口。
        self.assertNotRegex(route,r"\b(?:Min|Max)\s*\(")

    def test_nested_tiling_types_have_op_registration(self):
        # TBE 解析嵌套字段需要 TypeOp 注册；C++ 类型存在并不足够。
        nested=(ROOT/"csrc/src/copy_sfa_mtp_c8/op_host/a5_copy_sfa_mtp_c8_tiling.h").read_text()
        base=(ROOT/"csrc/src/sparse_tail_attention_mtp_c8/op_host/kv_quant_sparse_flash_attention_mtp_tiling.h").read_text()
        source=base+"\n"+nested
        registrations=dict(re.findall(
            r"REGISTER_TILING_DATA_CLASS\(\s*(\w+)\s*,\s*(\w+)\s*\)",source))
        fields=re.findall(r"TILING_DATA_FIELD_DEF_STRUCT\(\s*(\w+)\s*,",source)
        self.assertTrue(fields)
        for field in fields:
            self.assertEqual(registrations.get(field+"Op"),field,field)

    def test_cpu_plan_replaces_token_match(self):
        route=(ROOT/"csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_routes.h").read_text()
        self.assertNotIn("void Match()",route)
        self.assertNotIn("LoadPrepared(earlier)",route)
        self.assertNotIn("misses_.GetValue",route)
        self.assertIn("DataCopyPad(ordinals_,routes[first]",route)
        self.assertIn("const uint32_t ordinal=begin_+local",route)

    def test_single_op_perf_uses_fixed_miss_and_msprof(self):
        from analyze_copy_sfa_msprof import analyze as single
        tasks=[]
        for i in range(4):
            if i==0: tasks.append(Task("A5CopySfaMtpC8",0,500))
            tasks += [Task("A5CopySfaMtpC8",i*2000+600,302),
                      Task("A5SparseTailAttentionMtpC8",i*2000+1000,300)]
        with patch("analyze_copy_sfa_msprof.read_tasks",return_value=tasks):
            result=single(Path("absent"),1,3)
        self.assertEqual(result["samples"],3)
        self.assertEqual(result["union_payload_bytes"],8396800)
        self.assertEqual(result["discarded_capture_calls"],1)
        self.assertEqual(result["gate"],"PASS")
        tasks=[Task(t.name,t.start_us,310) if t.name=="A5CopySfaMtpC8" else t for t in tasks]
        with patch("analyze_copy_sfa_msprof.read_tasks",return_value=tasks):
            self.assertEqual(single(Path("absent"),1,3)["gate"],"FAIL")

    def test_buffers_and_raw_lifetime(self):
        vector=(KERNEL/"kv_quant_sparse_flash_attention_service_vector_mla.h").read_text()
        code=vector.split("void QSFAVectorService<TEMPLATE_ARGS>::ProcessSparseKv",1)[1].split("::ProcessVec1",1)[0]
        self.assertLess(code.index("remote.AcquireRaw("),code.index("remote.Load("))
        self.assertLess(code.index("DequantKv("),code.index("remote.Install("))
        self.assertLess(code.index("CopyOutKvUb2L1("),code.index("remote.Install("))
        publish=code.index("if (s2 == sparseS2End) PublishRemoteTile")
        self.assertLess(code.index("CopyOutKvUb2L1("),publish)
        self.assertLess(publish,code.index("remote.Install("))
        release=code.index("stage0OutQue.FreeTensor(kvDequantOutUb)",publish)
        self.assertLess(publish,release)
        self.assertLess(release,code.index("remote.Install("))
        self.assertNotIn("remote.Index",code)
        self.assertLess(code.index("remote.Install("),code.index("stage0InQue.FreeTensor(kvInUb);",publish))
        # 无安装 chunk 在解量化后、输出队列/L1前释放，安装 chunk 保留原有晚释放。
        self.assertLess(code.index("remote.Load("),code.index("const bool installRaw = remote.NeedsInstall()"))
        early=code.index("if (!installRaw)")
        self.assertLess(code.index("DequantKv("),early)
        self.assertLess(code.index("stage0InQue.FreeTensor(kvInUb);",early),
                        code.index("stage0OutQue.EnQue(kvDequantOutUb)"))
        self.assertLess(publish,code.index("if (installRaw)"))
        self.assertLess(code.index("if (installRaw)"),code.index("remote.Install("))
        route=(ROOT/"csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_routes.h").read_text()
        self.assertIn("bool NeedsInstall() const { return hasInstall_ && !error_; }",route)
        self.assertNotIn("ReleaseRaw",route)
        self.assertNotIn("Fence<HardEvent::MTE3_MTE2>",route)
        self.assertIn("WaitFlag<HardEvent::MTE3_MTE2>(m3m2_[rawIndex_])",route)
        self.assertIn("SetFlag<HardEvent::MTE3_MTE2>(m3m2_[rawIndex_])",route)
        self.assertIn("DataCopyExtParams copy{1,656,0,0,0}",route)
        self.assertNotIn("mirror_[token]",route)
        self.assertIn("if (q_==indexLastQuery_)",route)
        index=(ROOT/"csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_mirror_aic.h").read_text()
        self.assertIn("(end_-cursor_+remainingTiles-1)/remainingTiles",index)
        self.assertNotIn("DataCopy",index)
        self.assertNotIn("Sort32",index)
        self.assertIn("installs!=count",route)
        self.assertEqual(49152+21504+39168+16896+32768+1536+512+32768+2048+2048,198400)

    def test_epilog_after_l1_ready_and_math_submission(self):
        vector=(KERNEL/"kv_quant_sparse_flash_attention_service_vector_mla.h").read_text()
        v0=vector.split("void QSFAVectorService<TEMPLATE_ARGS>::ProcessVec0",1)[1].split("::ProcessSparseKv",1)[0]
        self.assertNotIn("remote.FinishQuery",v0)
        self.assertNotIn("remote.Progress",v0)
        self.assertIn("remote.EndV0()",v0)
        kernel=(KERNEL/"kv_quant_sparse_flash_attention_kernel_mla.h").read_text()
        self.assertLess(kernel.index("this->vecBlock.ProcessVec2("),kernel.index("this->vecBlock.remote.FinishQuery()"))
        self.assertIn("mirrorIndex.Advance(remainingTiles,runInfo[taskId%3].s1oIdx)",kernel)
        route=(ROOT/"csrc/src/copy_sfa_mtp_c8/op_kernel/copy_sfa_routes.h").read_text()
        finish=route.split("inline void FinishAll()",1)[1]
        self.assertLess(finish.index("DrainRaw()"),finish.index("SyncAll()"))

    def test_wire_spec_schema_and_no_runtime_placeholder(self):
        op=next(x for x in json.loads((ROOT/"csrc/ops_c8.json").read_text()) if x["op"]=="A5CopySfaMtpC8")
        self.assertEqual([x["name"] for x in op["input_desc"]],
            ["query","packed_kv","prepared_slots","block_table","actual_q","req_pool_entries","generation","ordering_ticket","mirror"])
        binding=(ROOT/"torch_extension/csrc/npu_copy_sfa_mtp_c8.cpp").read_text()
        schema=binding.split('m.def("copy_sfa_mtp_c8_out(',1)[1].split(');',1)[0]
        self.assertIn("-> ()",schema)
        for name in ("context","completion","reply","owners","profile"):
            self.assertNotIn(name,schema)
        self.assertIn("A5CopySfaMtpC8",(ROOT/"csrc/build_c8_ops.sh").read_text())

    def test_profile_not_sum_of_maxima(self):
        sample=[9,0,1000,2000,3000,4000,5000,6000,100,120,200,10000,5,5,0,0]+[100,200,300,400,500,600,7,10]+[0]*8
        raw=[[[[sample.copy() for _ in range(2)] for _ in range(4)]]]
        out=records(raw,[[9]],profile_version=4)
        self.assertEqual(len(out),8)
        self.assertEqual(out[0]["route_prepare_us"],1)
        self.assertEqual(out[0]["v0_window_us"],9.9)
        self.assertEqual(out[0]["miss_plan_load_us"],2)
        self.assertEqual(out[0]["profile_version"],4)
        self.assertEqual(out[0]["aic_mirror_update_us"],.2)
        self.assertEqual(out[0]["aic_mirror_tail_us"],.3)
        self.assertEqual(out[0]["aic_mirror_records"],600)
        self.assertEqual(out[0]["aic_mirror_stores"],7)
        with self.assertRaises(ValueError): records(raw,[[9]],profile_version=1)
        raw[0][0][0][0][0]=1
        with self.assertRaises(ValueError): records(raw,[[9]],profile_version=2)
        with self.assertRaises(ValueError): records(raw,[[9]],profile_version=3)


if __name__=="__main__": unittest.main()
