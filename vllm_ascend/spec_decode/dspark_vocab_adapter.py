"""Load-time DSpark reduced-vocabulary repair for the R6 V1 runner.

No sampling or per-token work is added. d2t contains offsets, t2d a mask.
"""
import torch
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod


def track_checkpoint(model, weights):
    model._dspark_checkpoint_head = False
    model._dspark_checkpoint_d2t = None
    model._dspark_checkpoint_t2d = None
    for name, weight in weights:
        if name in ("lm_head.weight", "model.lm_head.weight"):
            model._dspark_checkpoint_head = True
        elif name == "d2t":
            if weight.dtype != torch.int64 or weight.ndim != 1:
                raise ValueError("DSpark d2t must be a one-dimensional int64 offset table")
            model._dspark_checkpoint_d2t = weight.detach().cpu().clone()
        elif name == "t2d":
            if weight.dtype != torch.bool or weight.ndim != 1:
                raise ValueError("DSpark t2d must be a one-dimensional bool vocabulary mask")
            model._dspark_checkpoint_t2d = weight.detach().cpu().clone()
        yield name, weight


def validate_mapping(model, target_vocab_size):
    offsets = getattr(model, "_dspark_checkpoint_d2t", None)
    if offsets is None:
        raise ValueError("Reduced-vocabulary DSpark checkpoint is missing d2t")
    count = model.config.draft_vocab_size
    if offsets.shape != (count,) or count <= 0:
        raise ValueError("DSpark d2t size disagrees with draft_vocab_size")
    ids = torch.arange(count, dtype=torch.int64) + offsets
    if ids[0].item() < 0 or ids[-1].item() >= target_vocab_size or not bool(torch.all(ids[1:] > ids[:-1])):
        raise ValueError("DSpark d2t must select increasing, distinct target vocabulary rows in range")
    mask = getattr(model, "_dspark_checkpoint_t2d", None)
    if mask is not None:
        if mask.shape != (target_vocab_size,) or not torch.equal(torch.where(mask)[0], ids):
            raise ValueError("DSpark t2d mask disagrees with arange(draft_vocab_size) + d2t")
    elif not model._dspark_checkpoint_head:
        raise ValueError("Headless DSpark checkpoint requires t2d to verify the head row selection")
    loaded = model.draft_id_to_target_id.detach().cpu()
    if not torch.equal(loaded, offsets):
        raise ValueError("DSpark runtime d2t differs from checkpoint offsets")
    return ids


@torch.no_grad()
def settle_draft_head(draft, target, rotation=None):
    if getattr(draft, "draft_id_to_target_id", None) is None:
        return
    if not hasattr(draft, "_dspark_checkpoint_head"):
        raise ValueError("DSpark checkpoint tracking hook was not installed")
    target_head = getattr(target, "lm_head", None)
    if target_head is None:
        raise ValueError("DSpark requires target language model lm_head")
    target_vocab_size = target_head.org_vocab_size
    ids = validate_mapping(draft, target_vocab_size)
    if not draft._dspark_checkpoint_head:
        head = draft.lm_head
        for label, layer in (("target", target_head), ("draft", head)):
            if not isinstance(getattr(layer, "quant_method", None), UnquantizedEmbeddingMethod):
                raise ValueError(f"Headless DSpark needs an unquantized {label} LM head; export an explicit draft head otherwise")
        source = target_head.weight
        if source.shape[1] != head.weight.shape[1]:
            raise ValueError("DSpark target/draft LM head hidden sizes differ")
        group = getattr(target_head, "comm_group", None)
        tp_size = target_head.tp_size
        if tp_size > 1 and group is None:
            raise ValueError("Target LM head TP group is unavailable")
        shard = target_head.shard_indices
        rows = torch.where((ids >= shard.org_vocab_start_index) & (ids < shard.org_vocab_end_index))[0]
        # Selection happens once, using CPU indices and the target head's group.
        full = torch.zeros((ids.numel(), source.shape[1]), dtype=source.dtype, device=source.device)
        local_ids = (ids[rows] - shard.org_vocab_start_index).to(source.device)
        full.index_copy_(0, rows.to(source.device), source.index_select(0, local_ids))
        if tp_size > 1:
            full = group.all_reduce(full)
        if rotation is not None:
            if rotation.shape != (source.shape[1], source.shape[1]):
                raise ValueError("DSpark QuaRot matrix has incompatible dimensions")
            full = (full.float() @ rotation.to(device=full.device, dtype=torch.float32).T).to(source.dtype)
        head.weight_loader(head.weight, full.to(dtype=head.weight.dtype))
        # get_model() has already postprocessed weights; rebuild the 310P NZ cache.
        head.quant_method.process_weights_after_loading(head)
        draft._dspark_derived_head = True
    # No checkpoint-sized scratch buffers are retained after startup.
    draft._dspark_checkpoint_d2t = None
    draft._dspark_checkpoint_t2d = None
