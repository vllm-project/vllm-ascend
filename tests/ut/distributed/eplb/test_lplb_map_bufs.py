# v4 持久 map 缓冲（_map_bufs：ratio/ow）的回归——步级流水移除后改为
# 逐层 redirect 路径验证（2026-11-21）：
# 1) 重复调用输出恒等（缓冲复用无残留态）；
# 2) 表重建失效重建（边数/形状随新表变）。

import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner


def _placement_to_global_map(rank_slots, n_logical):
    ep_size = len(rank_slots)
    m = torch.full((ep_size, n_logical), -1, dtype=torch.int32)
    for r, slots in enumerate(rank_slots):
        for slot, e in enumerate(slots):
            m[r, e] = slot
    return m


def _two_layer_case():
    rank_slots = [
        [0, 1, 4],
        [2, 3, 4],
        [4, 5, 0],
        [6, 7, 2],
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=8)
    log2phy = torch.tensor([0, 1, 3, 4, 2, 7, 9, 10], dtype=torch.int32)
    return global_map, log2phy


def _make_planner():
    planner = LplbPlanner(
        SimpleNamespace(
            lplb_min_tokens=0,
            lplb_dikin_iters=5,
            lplb_debug=False,
            lplb_use_npu_solve=False,
            lplb_use_npu_count_map=False,
            lplb_refine_from=1,
        )
    )
    global_map, log2phy = _two_layer_case()
    layers = []
    for _ in range(2):
        layers.append(
            SimpleNamespace(
                global_expert_map=global_map.clone(),
                log2phy=log2phy.clone(),
                get_log2phy_map=lambda: log2phy.clone(),
            )
        )
    planner.build_all_layers(layers)
    planner.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
    planner.update_layer_tables(1, global_map, log2phy.clone(), heat=torch.ones(8))
    return planner


def _concentrated():
    return torch.zeros(64, 2, dtype=torch.int64)


def _run_step(planner, batch):
    return [planner.redirect(0, batch, False, None), planner.redirect(1, batch, False, None)]


class TestMapBufPersistence(unittest.TestCase):
    """v4 持久 map 缓冲：重复调用输出恒等（无残留态）+ 表重建失效重建。"""

    def test_repeated_calls_identical(self):
        a = _make_planner()
        outs1 = [_run_step(a, _concentrated()) for _ in range(3)]
        outs2 = [_run_step(a, _concentrated()) for _ in range(3)]
        for x, y in zip(outs1, outs2):
            for u, v in zip(x, y):
                self.assertEqual(u is None, v is None)
                if u is not None:
                    self.assertTrue(torch.equal(u, v))
        self.assertTrue(a._map_bufs)  # 缓冲已建立且被复用

    def test_map_bufs_invalidated_on_rebuild(self):
        p = _make_planner()
        _run_step(p, _concentrated())
        self.assertTrue(p._map_bufs)
        old = p._map_bufs.get(0)
        global_map, log2phy = _two_layer_case()
        p.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
        self.assertNotIn(0, p._map_bufs)  # 已失效
        _run_step(p, _concentrated())
        self.assertIsNot(p._map_bufs.get(0), old)  # 重建后是新缓冲


if __name__ == "__main__":
    unittest.main()
