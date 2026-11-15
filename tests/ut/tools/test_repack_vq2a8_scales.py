# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify scale repacking against independently constructed checkpoint bytes."""

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from tools import repack_vq2a8_scales as repacker

SCALE_NAMES = tuple(f"layers.0.ffn.experts.0.{projection}.out_dim_scale" for projection in ("w13", "w2"))
# Include the first non-aligned scale observed in the 20261113 checkpoint.
SCALE_BITS = (0x3844924A, 0x3DCCCCCD, 0x3F8CCCCD, 0x3F800000, 0x00002001, 0x7F7FFFFF, 0x00800001, 0x3F801FFF)
LOW_BITS_MASK = (1 << 13) - 1


def write_safetensors(path, tensors):
    header = {"__metadata__": {"format": "pt", "fixture": "preserve header bytes"}}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header, indent=2).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


def read_safetensors(path):
    data = path.read_bytes()
    header_size = struct.unpack_from("<Q", data)[0]
    payload_base = 8 + header_size
    header = json.loads(data[8:payload_base])
    tensors = {
        name: data[payload_base + entry["data_offsets"][0] : payload_base + entry["data_offsets"][1]]
        for name, entry in header.items()
        if name != "__metadata__"
    }
    return data[:payload_base], tensors


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def make_source(root, *, invalid_down_bits=None):
    root.mkdir()
    config = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "hidden_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 1,
        "n_routed_experts": 1,
        "num_experts_per_tok": 1,
        "quantization_config": {"quant_method": "vq2a8", "format": "vq2_mixed_gs32_source", "format_version": 3},
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_bytes(b'{"fixture": "keep exact bytes"}\n')
    (root / "tokenizer_config.json").write_bytes(b'{ "tokenizer_class": "TokenizersBackend" }\n')
    (root / "generation_config.json").write_bytes(b'{"eos_token_id": 1}\n')
    values = list(SCALE_BITS * 8)
    down_values = list(reversed(values))
    if invalid_down_bits is not None:
        down_values[-1] = invalid_down_bits
    shards = {
        "model-00001-of-00003.safetensors": {
            SCALE_NAMES[0]: ("U64", [64], struct.pack("<64Q", *values)),
            "model.embed_tokens.weight": ("BF16", [4], b"\x80\x80\x01\x02\x03\x04\x05\x06"),
        },
        "model-00002-of-00003.safetensors": {
            SCALE_NAMES[1]: ("U64", [64], struct.pack("<64Q", *down_values)),
            "model.norm.weight": ("F32", [2], struct.pack("<II", 0x3F8CCCCD, 0x80000000)),
        },
        "model-00003-of-00003.safetensors": {
            "model.unrelated.weight": ("U8", [256], bytes(range(256))),
        },
    }
    weight_map = {}
    total_size = 0
    for filename, tensors in shards.items():
        write_safetensors(root / filename, tensors)
        weight_map.update({name: filename for name in tensors})
        total_size += sum(len(tensor[2]) for tensor in tensors.values())
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    return root


def test_truncate_scales_preserves_effective_bits_and_does_not_round():
    source = struct.pack(f"<{len(SCALE_BITS)}Q", *SCALE_BITS)
    original = bytes(source)

    packed, _ = repacker.truncate_scales(source, name=SCALE_NAMES[0])

    actual = struct.unpack(f"<{len(SCALE_BITS)}Q", packed)
    assert actual == tuple(value & ~LOW_BITS_MASK for value in SCALE_BITS)
    assert actual[0] == 0x38448000
    assert actual[1] == 0x3DCCC000  # Rounding would instead produce 0x3DCCE000.
    assert source == original
    assert len(packed) == len(source)
    assert all(before >> 13 == after >> 13 for before, after in zip(SCALE_BITS, actual))


@pytest.mark.parametrize(
    "bits",
    [
        0x00000000,  # Zero.
        0x80000000,  # Negative zero.
        0xBF800000,  # Negative finite scale.
        0x7F800000,  # Positive infinity.
        0xFF800000,  # Negative infinity.
        0x7FC00001,  # Quiet NaN.
        0x7F800001,  # Signaling NaN.
        0x13F800000,  # Nonzero high 32 bits.
        0x800000003F800000,  # Nonzero highest bit of U64 storage.
        0x00000001,  # Positive value that truncates to zero.
        0x00001FFF,  # Largest value that truncates to zero.
    ],
)
def test_truncate_scales_rejects_invalid_values(bits):
    with pytest.raises(ValueError):
        repacker.truncate_scales(struct.pack("<QQQ", 0x3F800001, bits, 0x3F800000), name=SCALE_NAMES[0])


@pytest.mark.parametrize("length", [1, 7, 9])
def test_truncate_scales_rejects_partial_u64(length):
    with pytest.raises(ValueError):
        repacker.truncate_scales(b"\0" * length, name=SCALE_NAMES[0])


def test_repack_preserves_source_headers_and_unrelated_files(tmp_path):
    source = make_source(tmp_path / "source")
    original = snapshot(source)
    output = tmp_path / "repacked"

    report = repacker.repack(source, output)

    assert isinstance(report, dict)
    assert output.is_dir()
    assert snapshot(source) == original
    changed = []
    for source_file in source.iterdir():
        output_file = output / source_file.name
        if source_file.suffix != ".safetensors":
            assert output_file.read_bytes() == source_file.read_bytes()
            continue
        source_header, source_tensors = read_safetensors(source_file)
        output_header, output_tensors = read_safetensors(output_file)
        assert output_header == source_header
        assert output_tensors.keys() == source_tensors.keys()
        for name, data in source_tensors.items():
            if name in SCALE_NAMES:
                expected = b"".join(
                    struct.pack("<Q", value & ~LOW_BITS_MASK) for (value,) in struct.iter_unpack("<Q", data)
                )
                assert output_tensors[name] == expected
                assert output_tensors[name] != data
                changed.append(name)
            else:
                assert output_tensors[name] == data
    assert sorted(changed) == sorted(SCALE_NAMES)
    untouched = "model-00003-of-00003.safetensors"
    assert (output / untouched).read_bytes() == (source / untouched).read_bytes()


def test_dry_run_does_not_write_any_files_or_directories(tmp_path):
    source = make_source(tmp_path / "source")
    before = snapshot(tmp_path)
    directories = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_dir())
    output = tmp_path / "new-parent" / "repacked"

    report = repacker.repack(source, output, dry_run=True)

    assert isinstance(report, dict)
    assert not output.parent.exists()
    assert snapshot(tmp_path) == before
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_dir()) == directories


@pytest.mark.parametrize("existing_type", ["file", "directory"])
def test_repack_refuses_existing_output(tmp_path, existing_type):
    source = make_source(tmp_path / "source")
    output = tmp_path / "existing"
    if existing_type == "directory":
        output.mkdir()
        (output / "sentinel").write_bytes(b"must survive")
    else:
        output.write_bytes(b"must survive")
    before = snapshot(tmp_path)

    with pytest.raises((ValueError, FileExistsError)):
        repacker.repack(source, output)

    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("relative_output", [".", "repacked", "nested/repacked"])
def test_repack_refuses_output_inside_source(tmp_path, relative_output):
    source = make_source(tmp_path / "source")
    before = snapshot(source)

    with pytest.raises((ValueError, FileExistsError)):
        repacker.repack(source, source / relative_output)

    assert snapshot(source) == before
    assert not (source / "repacked").exists()
    assert not (source / "nested").exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_invalid_scale_in_later_shard_does_not_publish_output(tmp_path, dry_run):
    source = make_source(tmp_path / "source", invalid_down_bits=0x7F800000)
    before = snapshot(source)
    output = tmp_path / "repacked"

    with pytest.raises(ValueError):
        repacker.repack(source, output, dry_run=dry_run)

    assert not output.exists()
    assert snapshot(source) == before


@pytest.mark.parametrize("declaration", [{"unknown_layout": "unsupported"}, {"format_version": 4}])
def test_repack_rejects_extra_or_contradictory_quantization_config(tmp_path, declaration):
    source = make_source(tmp_path / "source")
    config_path = source / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["quantization_config"].update(declaration)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    before = snapshot(source)
    output = tmp_path / "repacked"

    with pytest.raises(ValueError, match="source-v3"):
        repacker.repack(source, output)

    assert not output.exists()
    assert snapshot(source) == before


@pytest.mark.parametrize("shard", ["model-00003-of-00003.safetensors", "../outside.safetensors"])
def test_repack_rejects_wrong_or_escaping_weight_map(tmp_path, shard):
    source = make_source(tmp_path / "source")
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["weight_map"][SCALE_NAMES[0]] = shard
    index_path.write_text(json.dumps(index), encoding="utf-8")
    before = snapshot(source)
    output = tmp_path / "repacked"

    with pytest.raises(ValueError, match="weight_map"):
        repacker.repack(source, output)

    assert not output.exists()
    assert snapshot(source) == before


@pytest.mark.parametrize(("dtype", "shape"), [("I64", [64]), ("U64", [8, 8])])
def test_repack_rejects_scale_dtype_or_shape(tmp_path, dtype, shape):
    source = make_source(tmp_path / "source")
    shard_path = source / "model-00001-of-00003.safetensors"
    raw_header, payloads = read_safetensors(shard_path)
    header = json.loads(raw_header[8:])
    tensors = {
        name: (entry["dtype"], entry["shape"], payloads[name])
        for name, entry in header.items()
        if name != "__metadata__"
    }
    tensors[SCALE_NAMES[0]] = (dtype, shape, payloads[SCALE_NAMES[0]])
    write_safetensors(shard_path, tensors)
    before = snapshot(source)
    output = tmp_path / "repacked"

    with pytest.raises(ValueError, match="scale dtype/shape"):
        repacker.repack(source, output)

    assert not output.exists()
    assert snapshot(source) == before


def test_copy_failure_keeps_partial_files_outside_published_output(tmp_path, monkeypatch):
    source = make_source(tmp_path / "source")
    before = snapshot(source)
    output = tmp_path / "repacked"
    original_copy = repacker.copy_repacked_file
    destinations = []

    def fail_second_copy(plan, destination):
        destinations.append(destination)
        if len(destinations) == 2:
            raise OSError("simulated write failure")
        return original_copy(plan, destination)

    monkeypatch.setattr(repacker, "copy_repacked_file", fail_second_copy)

    with pytest.raises(OSError, match="simulated write failure"):
        repacker.repack(source, output)

    assert len(destinations) == 2
    assert destinations[0].is_file()
    assert destinations[0].parent != output
    assert not output.exists()
    assert snapshot(source) == before


def test_dry_run_cli(tmp_path):
    source = make_source(tmp_path / "source")
    output = tmp_path / "repacked"
    before = snapshot(source)

    result = subprocess.run(
        [
            sys.executable,
            str(Path(repacker.__file__).resolve()),
            "--source",
            str(source),
            "--output",
            str(output),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert not output.exists()
    assert snapshot(source) == before
