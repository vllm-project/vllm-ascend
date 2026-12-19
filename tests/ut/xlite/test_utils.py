# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


class _OldModelConfig:
    pass


class _IndexKpoolDescriptor:
    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        return instance.__dict__["_native_index_kpool"]

    def __set__(self, instance, value):
        instance.__dict__["_native_index_kpool"] = value


class _NewModelConfig:
    index_kpool = _IndexKpoolDescriptor()

    def __init__(self):
        # Native extension initialization bypasses the Python compatibility mixin.
        self.__dict__["_native_index_kpool"] = 3


class _Model:
    pass


def _load_xmodel_config(monkeypatch, model_config):
    xlite_c: Any = ModuleType("xlite._C")
    xlite_c.Model = _Model
    xlite_c.ModelConfig = model_config
    xlite: Any = ModuleType("xlite")
    xlite.__path__ = []
    xlite._C = xlite_c

    logger: Any = ModuleType("vllm.logger")
    logger.logger = logging.getLogger(__name__)
    vllm: Any = ModuleType("vllm")
    vllm.__path__ = []
    vllm.logger = logger

    for name, module in {
        "torch_npu": ModuleType("torch_npu"),
        "vllm": vllm,
        "vllm.logger": logger,
        "xlite": xlite,
        "xlite._C": xlite_c,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    module_name = f"_xlite_utils_{model_config.__name__}"
    source = Path(__file__).parents[3] / "vllm_ascend" / "xlite" / "utils.py"
    spec = importlib.util.spec_from_file_location(module_name, source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module.XModelConfig


def _config(monkeypatch, model_config):
    config = _load_xmodel_config(monkeypatch, model_config)()
    config._logger = None
    return config


def test_old_model_config_index_kpool_defaults_to_one(monkeypatch):
    config = _config(monkeypatch, _OldModelConfig)

    assert config.index_kpool == 1


def test_old_model_config_index_kpool_can_be_set(monkeypatch):
    config = _config(monkeypatch, _OldModelConfig)

    config.index_kpool = 4

    assert config.index_kpool == 4


def test_new_model_config_index_kpool_uses_native_descriptor(monkeypatch):
    config = _config(monkeypatch, _NewModelConfig)

    assert config.index_kpool == 3
    config.index_kpool = 4

    assert config.index_kpool == 4
    assert config.__dict__["_native_index_kpool"] == 4
    assert "_index_kpool_val" not in config.__dict__
