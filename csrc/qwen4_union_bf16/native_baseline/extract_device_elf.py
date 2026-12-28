"""Extract the single CANN device ELF; build-time only, never inference-time."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("input")
p.add_argument("output")
a = p.parse_args()
data = Path(a.input).read_bytes()
if data[:6] != b"\x7fELF\x02\x01":
    raise ValueError("Expected ELF64 little endian compiler output")
offset = struct.unpack_from("<Q", data, 40)[0]
size, count, names_index = struct.unpack_from("<HHH", data, 58)
if size < 64 or offset + size * count > len(data):
    raise ValueError("Invalid ELF section table")
sections = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * size) for i in range(count)]
names_section = sections[names_index]
names = data[names_section[4] : names_section[4] + names_section[5]]
found = []
for x in sections:
    name = names[x[0] : names.find(b"\0", x[0])]
    if name == b".aicore_binary":
        found.append(data[x[4] : x[4] + x[5]])
if len(found) != 1 or not found[0].startswith(b"\x7fELF"):
    raise ValueError("Expected one embedded CANN ELF")
Path(a.output).write_bytes(found[0])
print(json.dumps({"output": a.output, "sha256": hashlib.sha256(found[0]).hexdigest()}))
