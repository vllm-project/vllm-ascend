# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA adapter sparse-C8 contract checks (impl-derived masks, packed-cache tuples).

The real sources import `torch_npu`/`xlite._C`, which CPU CI cannot load, so the
methods under test are AST-extracted and executed against stubs.
"""

import ast
from functools import reduce
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend" / "xlite" / "xlite.py"

_INDEXER_CACHE_TAG = ".indexer."


def _as_tuple(cache):
    return tuple(cache) if isinstance(cache, (list, tuple)) else (cache,)


def _dotted(obj, path, raises=False):
    try:
        return reduce(getattr, path.split("."), obj)
    except AttributeError:
        if raises:
            raise
        return None


def ast_method(owner: str, name: str, **extra):
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == owner)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    fn.returns = None
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        arg.annotation = None
    scope = {
        "torch": torch,
        "as_cache_tuple": _as_tuple,
        "_DUMMY_TENSOR": torch.empty(0),
        "_INDEXER_CACHE_TAG": _INDEXER_CACHE_TAG,
        "get_dotted_attr": _dotted,
        **extra,
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope[name]


def impl(runtime_has_indexer=True, sfa_c8=True, li_c8=False):
    return SimpleNamespace(
        runtime_has_indexer=runtime_has_indexer,
        enable_sparse_sfa_c8=sfa_c8,
        indexer=SimpleNamespace(enable_sparse_li_c8=li_c8),
    )


def layer_of(impl):
    return SimpleNamespace(self_attn=SimpleNamespace(mla_attn=SimpleNamespace(mla_attn=SimpleNamespace(impl=impl))))


def config_adapter(
    n_layers, impls, cache_dtype="int8", indexer_dtype="int8", hf_config=None, backend_fields=True, **xcfg
):
    # Mirror the backend-shipped XModelConfig: builds with the packed interface declare the C8
    # fields (with None defaults); older builds do not, which is what the version gate probes.
    fields = {"n_layers": n_layers, **xcfg}
    if backend_fields:
        fields.update(index_c8_mask=None, sfa_c8_mask=None)
    adp = SimpleNamespace(
        xlite_config=type("XConfig", (), fields)(),
        hf_text_config=hf_config
        or SimpleNamespace(
            indexer_types=["full"] * n_layers,
            index_head_dim=128,
            index_n_heads=32,
            index_topk=2048,
        ),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
            attention_config=SimpleNamespace(indexer_kv_dtype=indexer_dtype),
        ),
    )
    adp._get_layers_and_model_prefix = lambda: ([layer_of(i) for i in impls], "")
    ascend_config = SimpleNamespace(enable_sparse_sfa_c8=False, enable_sparse_li_c8=False)
    return adp, ascend_config


def build_config(adp, ascend_config):
    # The extracted method's zero-arg `super()` needs a __class__ cell; a plain stub covers it.
    fake_super = lambda: SimpleNamespace(_build_model_config=lambda: None)  # noqa: F841
    return ast_method(
        "DeepseekV32XliteModel",
        "_build_model_config",
        get_ascend_config=lambda: ascend_config,
        super=fake_super,
        AttnDSA=object(),
    )(adp)


def extract_adapter(n_layers, **xcfg):
    return SimpleNamespace(
        xlite_config=SimpleNamespace(
            n_layers=n_layers,
            kv_lora_rank=512,
            rope_head_dim=64,
            index_head_dim=128,
            index_full_mask=[True] * n_layers,
            **xcfg,
        ),
        dtype=torch.bfloat16,
    )


def extract(adp, layer_caches):
    kv_caches = {i: dict(entries) for i, entries in enumerate(layer_caches)}
    return ast_method("DeepseekV32XliteModel", "extract_kv_cache")(adp, kv_caches)


def caches(layer_caches):
    entries = []
    for i, (k, indexer) in enumerate(layer_caches):
        entry = {f"model.layers.{i}.self_attn.k_cache": k}
        if indexer is not None:
            entry[f"model.layers.{i}.self_attn.indexer.k_cache"] = indexer
        entries.append(entry)
    return entries


# ---- _build_model_config -------------------------------------------------------------------


def test_build_model_config_legacy_path_without_c8():
    hf_config = SimpleNamespace(
        indexer_types=["full", "sliding"], index_head_dim=128, index_n_heads=32, index_topk=2048
    )
    adp, ascend_config = config_adapter(2, [impl(), impl()], hf_config=hf_config)
    build_config(adp, ascend_config)
    assert adp.xlite_config.index_full_mask == [True, False]
    assert adp.xlite_config.index_c8_mask is None
    assert adp.xlite_config.sfa_c8_mask is None


def test_build_model_config_derives_masks_from_impls():
    impls = [impl(runtime_has_indexer=True, sfa_c8=True, li_c8=True), impl(runtime_has_indexer=False)]
    adp, ascend_config = config_adapter(2, impls)
    ascend_config.enable_sparse_sfa_c8 = ascend_config.enable_sparse_li_c8 = True
    build_config(adp, ascend_config)
    # The shared-indexer layer (second) loses both its indexer entry and its LI-C8 flag.
    assert adp.xlite_config.index_full_mask == [True, False]
    assert adp.xlite_config.index_c8_mask == [True, False]
    assert adp.xlite_config.sfa_c8_mask == [True, True]


def test_build_model_config_li_only_sets_li_mask():
    adp, ascend_config = config_adapter(1, [impl(li_c8=True)])
    ascend_config.enable_sparse_li_c8 = True
    build_config(adp, ascend_config)
    assert adp.xlite_config.index_c8_mask == [True]
    assert adp.xlite_config.sfa_c8_mask is None


def test_build_model_config_sfa_only_sets_sfa_mask():
    adp, ascend_config = config_adapter(1, [impl()])
    ascend_config.enable_sparse_sfa_c8 = True
    build_config(adp, ascend_config)
    assert adp.xlite_config.sfa_c8_mask == [True]
    assert adp.xlite_config.index_c8_mask is None


@pytest.mark.parametrize(("cache_dtype", "indexer_dtype"), [("fp8", "int8"), ("auto", "int8")])
def test_build_model_config_rejects_non_int8_sfa(cache_dtype, indexer_dtype):
    adp, ascend_config = config_adapter(1, [impl()], cache_dtype=cache_dtype, indexer_dtype=indexer_dtype)
    ascend_config.enable_sparse_sfa_c8 = True
    with pytest.raises(ValueError, match="int8"):
        build_config(adp, ascend_config)


def test_build_model_config_rejects_non_int8_li():
    adp, ascend_config = config_adapter(1, [impl(li_c8=True)], indexer_dtype="fp8")
    ascend_config.enable_sparse_li_c8 = True
    with pytest.raises(ValueError, match="int8"):
        build_config(adp, ascend_config)


def test_build_model_config_requires_backend_fields():
    adp, ascend_config = config_adapter(1, [impl()], backend_fields=False)
    ascend_config.enable_sparse_sfa_c8 = ascend_config.enable_sparse_li_c8 = True
    # No `index_c8_mask`/`sfa_c8_mask` fields: the xlite build predates the packed interface.
    with pytest.raises(RuntimeError, match="sparse-C8 support"):
        build_config(adp, ascend_config)


# ---- extract_kv_cache ----------------------------------------------------------------------


def test_extract_kv_cache_without_c8():
    adp = extract_adapter(1)
    knope, pe, index = torch.zeros(4, 128, 1, 512), torch.zeros(4, 128, 1, 64), torch.zeros(4, 128, 1, 128)
    (result,) = extract(adp, caches([((knope, pe), index)]))
    assert result == (knope, pe, index)


def test_extract_kv_cache_li_c8_pair():
    adp = extract_adapter(1, index_c8_mask=[True])
    main, index, scale = (
        torch.zeros(4, 128, 1, 512),
        torch.zeros(4, 128, 1, 128, dtype=torch.int8),
        torch.zeros(4, 128, 1, 1, dtype=torch.float16),
    )
    (result,) = extract(adp, caches([(main, (index, scale))]))
    assert result == (main, index, scale)


def test_extract_kv_cache_sfa_c8_packed_row():
    adp = extract_adapter(1, sfa_c8_mask=[True])
    packed, index = torch.zeros(4, 128, 1, 656, dtype=torch.int8), torch.zeros(4, 128, 1, 128)
    (result,) = extract(adp, caches([(packed, index)]))
    assert result[0] is packed
    # The PE slot is an empty placeholder; RoPE and scales are read from the packed row.
    assert result[1].shape == (0,) and result[1].dtype == torch.bfloat16
    assert result[2] is index


def test_extract_kv_cache_sfa_and_li_c8():
    adp = extract_adapter(1, index_c8_mask=[True], sfa_c8_mask=[True])
    packed = torch.zeros(4, 128, 1, 656, dtype=torch.int8)
    index, scale = torch.zeros(4, 128, 1, 128, dtype=torch.int8), torch.zeros(4, 128, 1, 1, dtype=torch.float16)
    (result,) = extract(adp, caches([(packed, (index, scale))]))
    assert result[0] is packed and result[1].shape == (0,)
    assert result[2] is index and result[3] is scale


def test_extract_kv_cache_shared_layer_under_sfa_c8():
    adp = extract_adapter(2, sfa_c8_mask=[True, True])
    adp.xlite_config.index_full_mask = [True, False]
    packed = torch.zeros(4, 128, 1, 656, dtype=torch.int8)
    result = extract(adp, caches([(packed, torch.zeros(4, 128, 1, 128)), (packed, None)]))
    # The shared layer carries no indexer entry; the dummy index slot keeps the tuple shape.
    assert result[1][0] is packed and result[1][1].shape == (0,)
    assert len(result[1]) == 3 and result[1][2].dtype == torch.float32 and result[1][2].numel() == 0


def test_extract_kv_cache_li_c8_arity_raises():
    adp = extract_adapter(1, index_c8_mask=[True])
    with pytest.raises(ValueError, match="missing indexer K scale"):
        extract(adp, caches([(torch.zeros(4, 128, 1, 512), torch.zeros(4, 128, 1, 128))]))


def test_extract_kv_cache_missing_entries_raise():
    adp = extract_adapter(1)
    with pytest.raises(ValueError, match="no attention cache"):
        extract(adp, [{}])
    with pytest.raises(ValueError, match="no index_k_cache"):
        extract(adp, [{"model.layers.0.self_attn.k_cache": torch.zeros(4, 128, 1, 512)}])
