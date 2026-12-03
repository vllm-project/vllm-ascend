"""Placement-time schedule for native pairwise Relief. One row per replica edge."""
from pathlib import Path
import torch

def build_relief_plan(table, ep_size, local_slots):
    if table.ndim!=2 or table.shape[0]!=3 or ep_size<=0 or local_slots<=0:
        raise ValueError("expected [home physical, copy physical, output slot] and positive geometry")
    native=table.detach().cpu().to(torch.int64)
    home=(native[0]//local_slots).tolist()
    copy=(native[1]//local_slots).tolist()
    slots=native[2].tolist()
    if any(k<0 or k>=ep_size for k in home+copy):
        raise ValueError("native table contains a physical expert outside the EP group")
    edges=sorted((slot,home[e],copy[e],e) for e,slot in enumerate(slots) if slot>=0)
    if len(edges)!=len({v[0] for v in edges}):raise ValueError("duplicate output slot")
    used=[];rounds=[]
    for slot,u,v,e in edges:
        if u==v:raise ValueError("replica edge must span different ranks")
        i=next((i for i,seen in enumerate(used) if u not in seen and v not in seen),len(used))
        if i==len(used):used.append(set());rounds.append([])
        used[i].update((u,v));rounds[i].append((u,v,e,slot))
    words=home+[value for rnd in rounds for edge in rnd for value in edge]
    return torch.tensor(words,dtype=torch.int32)

def load_relief():
    # The adjacent base DSO provides the original map kernel and runtime ABI.
    torch.ops.load_library(str(Path(__file__).with_name("liblplb_relief.so")))
def build_relief_plan_multi(rank_lists, phy_lists, ep_size, max_dup=4):
    """Multi-replica Relief schedule built straight from a placement.

    rank_lists[e] / phy_lists[e] list the ranks and physical expert ids hosting
    the replicas of logical expert e (>=1 entry each). Replicas are canonicalised
    by ascending physical id; groups larger than max_dup must be degraded to a
    single replica by the caller before this (out-of-scope -> static binding).
    Returns (plan, table, n_weights):
      plan  int32 words = replica_start[E+1] + replica_rank[T] + replica_slot[T]
                           + move_a[M] + move_b[M]   (T=entries, K=1 slots are -1)
      table int32 [8,E]  = rows phy_0..phy_3 | wslot_0..wslot_2 | K (-1 padding)
      n_weights = number of allocated weight slots (== sum of K over K>=2 groups)
    """
    experts = len(rank_lists)
    if len(phy_lists) != experts or experts == 0 or ep_size <= 0 or not 1 <= max_dup <= 4:
        raise ValueError("expected matching rank/phy lists over a non-empty EP group")
    start = [0]
    ranks = []
    slots = []
    pairs = []
    table = [[-1] * experts for _ in range(8)]
    n_weights = 0
    for e in range(experts):
        group = sorted(zip((int(v) for v in phy_lists[e]), (int(v) for v in rank_lists[e])))
        k = len(group)
        if not 1 <= k <= max_dup:
            raise ValueError("replica count per expert must be in [1, max_dup]")
        if len({phy for phy, _ in group}) != k or len({rank for _, rank in group}) != k:
            raise ValueError("replica ids and ranks must be unique within an expert")
        base = start[-1]
        for j, (phy, rank) in enumerate(group):
            if not 0 <= rank < ep_size:
                raise ValueError("replica rank outside the EP group")
            ranks.append(rank)
            table[j][e] = phy
            if k >= 2:
                slots.append(n_weights)
                table[4 + j][e] = n_weights if j < k - 1 else -1
                n_weights += 1
            else:
                slots.append(-1)
        table[7][e] = k
        start.append(base + k)
        for a in range(base, base + k - 1):
            for b in range(a + 1, base + k):
                pairs.append((a, b))
    words = start + ranks + slots + [a for a, _ in pairs] + [b for _, b in pairs]
    return torch.tensor(words, dtype=torch.int32), torch.tensor(table, dtype=torch.int32), n_weights
