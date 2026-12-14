# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

from torch import nn
from vllm.model_executor.models import utils as model_utils


def provision_draft_embedding(inner, config, text_config, embedding_cls, *, owns_embedding=False, prefix=""):
    """Run the loader hook omitted by tests that construct the inner target directly."""
    build = getattr(model_utils, "build_target_embed_for_drafter", None)
    if build is None:
        return

    target = nn.Module()
    target.model = inner
    config.model_config.get_vocab_size = lambda: text_config.vocab_size
    config.model_config.get_hidden_size = lambda: text_config.hidden_size
    draft_cls = SimpleNamespace(has_own_embed_tokens=owns_embedding)
    with (
        patch("vllm.model_executor.model_loader.utils.get_model_cls", return_value=draft_cls),
        patch.object(model_utils, "VocabParallelEmbedding", embedding_cls),
    ):
        build(target, config, prefix)
