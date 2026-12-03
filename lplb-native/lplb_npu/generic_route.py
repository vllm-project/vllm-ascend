"""Composite overload for EP geometries served by the original tensor LP."""
from types import SimpleNamespace
import torch
from vllm_ascend.distributed.eplb.lplb.planner import LplbPlanner

_FIELDS = ("a_static", "b_static", "c_vec", "edge_expert", "w_rows", "w_cols", "f_mat",
           "in_scope", "phy_orig", "phy_copy", "log2phy_static")

def make_plan(t):
    home = torch.where(t.in_scope, t.phy_orig, t.log2phy_static)
    table = torch.stack((home, t.phy_copy, t.in_scope.int() - 1)).int().contiguous()
    return [getattr(t, name) for name in _FIELDS] + [table]

def direct_ids(ids, width):
    # In this interval the segmented reference's 31-bit key is monotone in token position.
    return (ids.dtype == torch.int32 and ids.is_contiguous() and 0 < ids.numel() <= 2147483647 // 499
            and 0 < width <= 512 and width % 8 == 0)

def _finish(ids, local_counts, counts, plan, iters, prefix=None):
    t = SimpleNamespace(**dict(zip(_FIELDS, plan)))
    t.ep_size = t.f_mat.shape[0]
    t.n_edges = t.edge_expert.numel()
    t.n_logical = t.log2phy_static.numel()
    t.nv = t.a_static.shape[1]
    t.nc = t.a_static.shape[0]
    edges, avail, _ = LplbPlanner._solve_lp(t, counts.float(), iters)
    ratio = torch.zeros(t.n_logical, device=ids.device, dtype=torch.float32)
    ratio[t.edge_expert] = edges
    if prefix is None:
        result = LplbPlanner._map(None, t, ratio, local_counts, ids.reshape(-1).long())
    else:
        limits = torch.round(ratio * local_counts.float()).int()
        result = torch.ops.lplb_npu.route_ordered_map(ids, prefix, plan[-1], limits)
    return result.view_as(ids).to(ids.dtype), ratio, avail

def _entire(ids, plan, iters):
    width = plan[-1].size(1)
    if direct_ids(ids,width):
        local,prefix = torch.ops.lplb_npu.route_prepare(ids,width)
        return _finish(ids,local,local,plan,iters,prefix)
    local = torch.bincount(ids.reshape(-1).long(), minlength=width).int()
    return _finish(ids, local, local, plan, iters)

lib = torch.library.Library("lplb_npu", "FRAGMENT")
lib.define("route.generic(Tensor ids, Tensor[] plan, int iters) -> (Tensor, Tensor, Tensor)")
lib.define("route_finish.generic(Tensor ids, Tensor local_counts, Tensor global_counts, Tensor[] plan, int iters, Tensor? prefix=None) -> (Tensor, Tensor, Tensor)")
lib.impl("route.generic", _entire, "CompositeImplicitAutograd")
lib.impl("route_finish.generic", _finish, "CompositeImplicitAutograd")
