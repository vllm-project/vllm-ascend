"""Build each layer's invariant LP coefficients when its placement changes."""
import torch

def build_matrix_plan(replica_to_origin):
    group, duplicates = replica_to_origin.shape
    edges = group * duplicates
    columns = 2 * edges + group + 2
    stride = ((columns + 7) // 8) * 8
    template = torch.zeros((group + edges, stride), dtype=torch.float32)
    for rank in range(group):
        template[rank, 2 * edges + rank] = 1
        template[rank, 2 * edges + group] = -1
    for edge in range(edges):
        template[group + edge, edge] = 1
        template[group + edge, edges + edge] = 1
        template[group + edge, columns - 1] = -1

    # Order variable columns as in the original scalar row sum.
    lanes = torch.arange(duplicates, dtype=torch.int32)
    copy_edges = (replica_to_origin.cpu().int() * duplicates + lanes).sort(dim=1).values
    offset = ((edges + 7) // 8) * 8
    plan = torch.zeros(offset + template.numel(), dtype=torch.int32)
    plan[:edges].copy_(copy_edges.flatten())
    plan[offset:].copy_(template.flatten().view(torch.int32))
    return plan
