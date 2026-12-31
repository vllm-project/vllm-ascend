# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.model_loader import engram_ssd_loader as loader


def test_separate_and_mixed_shards_skip_before_read(tmp_path, monkeypatch):
    pure = ["layers.1.engram.embed." + part for part in ("weight", "scale")]
    mixed = ["model.layers.14.engram.embed." + part for part in ("weight", "scale")]
    files = {"pure": pure, "mixed": mixed + ["model.layers.14.engram.gate"], "ordinary": ["model.norm"]}
    mapping = {}
    for stem, keys in files.items():
        path = tmp_path / (stem + ".safetensors")
        save_file({k: torch.tensor([i]) for i, k in enumerate(keys)}, str(path))
        mapping.update(dict.fromkeys(keys, path.name))
    index = "model.safetensors.index.json"
    (tmp_path / index).write_text(json.dumps({"weight_map": mapping}))
    config = SimpleNamespace(load_format="ascend_engram_ssd", model_loader_extra_config={}, use_tqdm_on_load=False)
    obj = loader.EngramSSDModelLoader(config)
    assert config.load_format == "ascend_engram_ssd"
    assert obj.load_config.load_format == "safetensors"
    paths = [str(p) for p in tmp_path.glob("*.safetensors")]
    monkeypatch.setattr(obj, "_prepare_weights", lambda *a: (str(tmp_path), paths, True, index))
    original = loader.safe_open

    class CheckedShard:
        def __init__(self, path, **kw):
            assert Path(path).stem != "pure"
            self.shard = original(path, **kw)

        def __enter__(self):
            self.shard.__enter__()
            return self

        def __exit__(self, *exc):
            return self.shard.__exit__(*exc)

        def keys(self):
            return self.shard.keys()

        def get_tensor(self, key):
            assert key not in pure + mixed
            return self.shard.get_tensor(key)

    monkeypatch.setattr(loader, "safe_open", CheckedShard)
    source = obj.Source(str(tmp_path), None, prefix="test.")
    assert set(dict(obj._get_weights_iterator(source))) == {"test.model.norm", "test.model.layers.14.engram.gate"}
    loader.assert_external_tables_complete(str(tmp_path), [1, 14])
    # A second load of the same model after an incomplete checkpoint must not reuse its first ledger.
    monkeypatch.setattr(
        obj, "_prepare_weights", lambda *a: (str(tmp_path), [str(tmp_path / "ordinary.safetensors")], True, index)
    )
    list(obj._get_weights_iterator(source))
    with pytest.raises(RuntimeError):
        loader.assert_external_tables_complete(str(tmp_path), [1, 14])
