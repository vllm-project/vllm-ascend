# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch

from vllm_ascend._310p.models.qwen4_exp.qsa_sparse import _select_top_groups


def test_sparse_topk_is_independent_of_capture_padding():
    scores = torch.zeros(3, 513)
    scores[0, 505:] = 1
    scores[1, 511] = 1
    scores[1, 512] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    scores[2, 300:] = -torch.inf
    padded = torch.nn.functional.pad(scores, (0, 4096 - scores.shape[-1]), value=-torch.inf)

    eager = _select_top_groups(scores, 512)
    graph = _select_top_groups(padded, 512)
    torch.testing.assert_close(eager, graph)
    reference = scores.argsort(dim=-1, descending=True, stable=True)[..., :512]
    torch.testing.assert_close(eager, reference)
