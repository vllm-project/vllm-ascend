# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for scoped metadata layout reuse, without model/NPU bootstrap."""
import ast
import importlib.util
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]
GDN = ROOT / 'vllm_ascend/attention/gdn_attn_builder.py'
DRAFT = ROOT / 'vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py'


def load_methods(path, names, base=object, extra=None):
    tree = ast.parse(path.read_text())
    methods = [
        n for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(methods) == len(names)
    cls = ast.ClassDef(name='UnderTest',
                       bases=[ast.Name(id='Base', ctx=ast.Load())],
                       keywords=[],
                       body=methods,
                       decorator_list=[])
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), cls],
                        type_ignores=[])
    ns = {'Base': base, 'torch': torch, 'np': np, 'CUDAGraphMode': SimpleNamespace(FULL='FULL', NONE='NONE')}
    ns.update(extra or {})
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), ns)
    return ns['UnderTest']


def assert_metadata_equal(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_metadata_equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_metadata_equal(a, b)
    else:
        assert actual == expected


def test_gdn_signature_shared_and_views_isolated():
    C = load_methods(GDN, {'_get_decode_layout_key', '_compute_decode_layout_key'})
    c = SimpleNamespace(num_reqs=3,
                        num_actual_tokens=12,
                        is_prefilling=torch.zeros(3, dtype=torch.bool),
                        query_start_loc_cpu=torch.arange(4, dtype=torch.int32) * 4,
                        seq_lens_cpu_upper_bound=torch.ones(3, dtype=torch.int32) * 100)
    d = torch.full((3, ), 3, dtype=torch.int32)
    a = torch.ones(3, dtype=torch.int32)
    groups = [C() for _ in range(3)]
    count = [0]
    for g in groups:
        g.supports_update_block_table = g.use_full_cuda_graph = g.use_spec_decode = True
        g.num_spec = 3
        original = g._compute_decode_layout_key

        def counted(self, *args, original=original):
            count[0] += 1
            return original(*args)

        g._compute_decode_layout_key = MethodType(counted, g)
    expected = C._compute_decode_layout_key(groups[0], c, d, a, 3)
    cache = {}
    assert all(g._get_decode_layout_key(c, d, a, 3, cache) == expected for g in groups)
    assert count[0] == 1
    c.is_prefilling = c.is_prefilling.clone()
    c.is_prefilling[0] = True
    assert groups[0]._get_decode_layout_key(c, d, a, 3, cache) is None
    assert count[0] == 2
    assert groups[0]._get_decode_layout_key(c, None, a, 3, {}) is None


@pytest.mark.parametrize('n', [1, 25, 50])
@pytest.mark.parametrize('padding', [0, 8])
def test_draft_cached_query_keeps_dynamic_fields_current(n, padding):
    capture = lambda **kwargs: kwargs
    C = load_methods(DRAFT, {'_build_cached_qsa_decode_metadata'},
                     extra={'_base_speculator': SimpleNamespace(build_attn_metadata=capture)})
    core_path = Path(importlib.util.find_spec('vllm').origin).parent / 'v1/worker/gpu/spec_decode/speculator.py'
    Core = load_methods(core_path, {'_build_attn_metadata'}, extra={'build_attn_metadata': capture})
    o = C()
    p = n + padding
    o._draft_uniform_layout_cache = {}
    o.block_tables = SimpleNamespace(input_block_tables=[torch.arange(p * 4).view(p, 4)],
                                     slot_mappings=torch.arange(p * 2).view(2, p))
    o.input_buffers = SimpleNamespace(query_start_loc=torch.arange(p + 1, dtype=torch.int32),
                                      seq_lens=torch.full((p, ), 100, dtype=torch.int32),
                                      positions=torch.arange(p))
    o.max_model_len = 1000
    o.draft_max_seq_len = 200
    o.dcp_size = 1
    o.attn_groups = []
    o.kv_cache_config = None
    o.draft_is_prefilling = torch.zeros(p, dtype=torch.bool)
    desc = SimpleNamespace(num_reqs=p, num_tokens=p, cg_mode='NONE')
    q = np.arange(n + 1, dtype=np.int32)
    lengths = torch.arange(n, dtype=torch.int32) + 100
    first = o._build_cached_qsa_decode_metadata(n, desc, q, lengths, 1)
    assert_metadata_equal(first, Core._build_attn_metadata(o, n, desc, q, lengths, 1))
    first_q = first['query_start_loc_cpu']
    o.input_buffers.positions.add_(1)
    lengths.add_(7)
    second = o._build_cached_qsa_decode_metadata(n, desc, q, lengths, 2)
    assert_metadata_equal(second, Core._build_attn_metadata(o, n, desc, q, lengths, 2))
    expected = torch.empty(p + 1, dtype=torch.int32)
    expected[:n + 1] = torch.from_numpy(q)
    expected[n:] = n
    torch.testing.assert_close(second['query_start_loc_cpu'], expected)
    assert second['query_start_loc_cpu'].data_ptr() == first_q.data_ptr()
    assert second['max_query_len'] == 1
    torch.testing.assert_close(second['seq_lens_cpu_upper_bound'][:n], lengths + 2)
    assert torch.count_nonzero(second['seq_lens_cpu_upper_bound'][n:]) == 0
    assert second['seq_lens_cpu_upper_bound'].data_ptr() != first['seq_lens_cpu_upper_bound'].data_ptr()
    assert second['num_tokens'] == n
    # A new multistep scope cannot retain the preceding query buffer.
    o._draft_uniform_layout_cache = {}
    third = o._build_cached_qsa_decode_metadata(n, desc, q, lengths, 1)
    assert third['query_start_loc_cpu'].data_ptr() != first_q.data_ptr()


@pytest.mark.parametrize('architecture,dcp,pcp,mode,enabled', [('QSA', False, 1, 'NONE', True),
                                                               ('GDN', False, 1, 'NONE', False),
                                                               ('QSA', True, 1, 'NONE', False),
                                                               ('QSA', False, 2, 'NONE', False),
                                                               ('QSA', False, 1, 'PIECEWISE', False)])
@pytest.mark.parametrize('raises', [False, True])
def test_draft_scope_guards_and_exception_restore(architecture, dcp, pcp, mode, enabled, raises):
    seen = []

    class Base:

        def _multi_step_decode(self, *args):
            seen.append(self._draft_uniform_layout_cache is not None)
            if raises: raise RuntimeError('test')

    C = load_methods(DRAFT, {'_multi_step_decode'}, base=Base)
    o = C()
    o.attn_architecture = architecture
    o.use_dcp = dcp
    o.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp))
    previous = {
        'old': True
    }
    o._draft_uniform_layout_cache = previous
    args = (1, False, SimpleNamespace(cg_mode=mode), None, torch.ones(1), 3)
    if raises:
        with pytest.raises(RuntimeError, match='test'):
            o._multi_step_decode(*args)
    else:
        o._multi_step_decode(*args)
    assert seen == [enabled]
    assert o._draft_uniform_layout_cache is previous
