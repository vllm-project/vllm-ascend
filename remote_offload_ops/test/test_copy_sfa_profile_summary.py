"""纯 CPU 汇总回归：warmup、跨层、版本和长尾，不依赖设备。"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from copy_sfa_profile import ProfileSummary,read_log,SIMD_MARKER


def sample(step=0,layer=0,batch=17):
    generations=[step*8+layer*2+g+1 for g in range((batch+15)//16)]
    raw=[]
    for request in range(batch):
        queries=[]
        for q in range(4):
            blocks=[]
            for v in range(2):
                blocks.append([generations[request//16],0,1000,2000,0,4000,
                               8000 if q==0 and v==0 else 0,100,100,120,200,10000,
                               400 if q==0 and v==0 else 0,400,layer,request]+[0]*16)
            queries.append(blocks)
        raw.append(queries)
    return dict(profile_version=4,step=step,layer=layer,generations=generations,raw=raw)


class SummaryTest(unittest.TestCase):
    def test_resident_profile_has_no_installation(self):
        item=sample(batch=1); item["resident_input"]=True
        for pair in item["raw"][0]:
            for block in pair: block[5]=0; block[12]=0
        summary=ProfileSummary(); summary.add(item)
        output=io.StringIO()
        with redirect_stdout(output): summary.print()
        self.assertIn("resident_input=1",output.getvalue())
        self.assertTrue(all(r["resident_input"] for r in summary.samples))
        item["raw"][0][0][0][12]=1
        with self.assertRaises(ValueError): ProfileSummary().add(item)

    def test_warmup_layers_and_owner_not_diluted(self):
        summary=ProfileSummary(warmup=1)
        for step in range(3):
            for layer in range(2): summary.add(sample(step,layer))
        self.assertEqual(summary.discarded,2)
        self.assertEqual(len(summary.samples),2*2*17*8)
        summary.samples[-1]["miss_plan_load_us"]=123
        output=io.StringIO()
        with redirect_stdout(output): summary.print()
        text=output.getvalue()
        self.assertIn("steps=2 layers=2",text)
        self.assertIn("8.00/8.00",text)
        self.assertIn("miss_plan_load_us max=123.00 step=2 layer=1 G=1 request=16 Q=3 V=1",text)
        self.assertIn("阶段/不同核不可相加",text)

    def test_existing_v4_without_generations_and_mixed_log(self):
        item=sample(5,3)
        del item["generations"]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"run.log"
            path.write_text("other output\nCOPY_SFA_PROFILE_JSON "+json.dumps(item)+"\nDONE\n")
            summary=read_log(path,warmup=5)
            self.assertEqual(len(summary.samples),17*8)
            self.assertTrue(all(r["layer"]==3 for r in summary.samples))
            path.write_text(json.dumps(item))
            self.assertEqual(len(read_log(path).samples),17*8)

    def test_second_aiv_result_wait_is_reported(self):
        item=sample(batch=1)
        item["raw"][0][0][1][23]=27000
        summary=ProfileSummary(); summary.add(item)
        output=io.StringIO()
        with redirect_stdout(output): summary.print()
        self.assertIn("aiv_index_result_wait_us max=27.00 step=0 layer=0 G=0 request=0 Q=0 V=1",output.getvalue())
        self.assertIn("每请求 union miss：min=400 p50=400 max=400",output.getvalue())

    def test_reject_stale_bad_and_duplicate_data(self):
        summary=ProfileSummary()
        item=sample()
        item["profile_version"]=1
        with self.assertRaises(ValueError): summary.add(item)
        item=sample(); item["raw"][1][0][0][0]=999
        with self.assertRaises(ValueError): ProfileSummary().add(item)
        item=sample(); item["raw"][0][0][0][1]=0x3406
        with self.assertRaises(ValueError): ProfileSummary().add(item)
        summary=ProfileSummary(); summary.add(sample())
        with self.assertRaises(ValueError): summary.add(sample())
        summary=ProfileSummary(warmup=1); summary.add(sample())
        with self.assertRaises(ValueError): summary.print()

    def test_index_results_follow_owner_query_window(self):
        item=sample(batch=4)
        for request,end in enumerate((0,1,2,3)):
            item["raw"][request][0][0][6]=0
            for v in range(2): item["raw"][request][end][v][24]=end+1
            record=item["raw"][request][end][0]
            record[6]=19000; record[19]=19000; record[21]=400
        summary=ProfileSummary(); summary.add(item)
        owners=[r for r in summary.samples if r["index_result"] and r["subblock"]==0]
        self.assertEqual([r["query"] for r in owners],[0,1,2,3])
        self.assertEqual([r["aic_mirror_records"] for r in owners],[400]*4)
        output=io.StringIO()
        with redirect_stdout(output): summary.print()
        self.assertIn("query窗口：min=1 p50=2.5 max=4",output.getvalue())
        self.assertIn("aic_mirror_records p50=400.000",output.getvalue())
        item["raw"][3][3][1][24]=0
        with self.assertRaises(ValueError): ProfileSummary().add(item)

    def test_disabled_mirror_has_no_owner_or_handshake(self):
        item=sample(batch=2); item["update_mirror"]=False
        for queries in item["raw"]:
            for blocks in queries:
                for block in blocks: block[6]=0
        summary=ProfileSummary(); summary.add(item)
        self.assertFalse(any(r["index_result"] for r in summary.samples))
        self.assertEqual(sum(r["installed"] for r in summary.samples),800)
        output=io.StringIO()
        with redirect_stdout(output): summary.print()
        self.assertIn("update_mirror=0",output.getvalue())
        self.assertIn("每请求 union miss：min=400 p50=400 max=400",output.getvalue())
        item["raw"][0][0][1][23]=1
        with self.assertRaises(ValueError): ProfileSummary().add(item)

    def test_simd_counter_totals_and_no_aic_handshake(self):
        item=sample(batch=2)
        for queries in item["raw"]:
            for blocks in queries:
                for block in blocks:
                    block[6]=3000
                    block[25:32]=[SIMD_MARKER,16,1,65536,65536,4800,2000]
        summary=ProfileSummary(); summary.add(item)
        self.assertTrue(all(r["index_backend"]=="simd" and r["index_result"] for r in summary.samples))
        output=io.StringIO()
        with redirect_stdout(output): summary.print()
        self.assertIn("simd_mirror_windows/request p50=128",output.getvalue())
        self.assertIn("simd_mirror_read_bytes/request p50=524288",output.getvalue())
        self.assertNotIn("AIC mirror明细",output.getvalue())
        item["raw"][0][2][1][25]=0
        with self.assertRaises(ValueError): ProfileSummary().add(item)

    def test_simd_zero_miss_has_no_dma_and_disabled_rejects_marker(self):
        item=sample(batch=1)
        for blocks in item["raw"][0]:
            for block in blocks:
                block[6]=0; block[12]=0; block[13]=0; block[25]=SIMD_MARKER
        summary=ProfileSummary(); summary.add(item)
        self.assertEqual(sum(r["simd_mirror_read_bytes"] for r in summary.samples),0)
        item["update_mirror"]=False
        with self.assertRaises(ValueError): ProfileSummary().add(item)


if __name__=="__main__": unittest.main()
