"""Lossless transport of CPU LayerTables and node-local single-flight presolve."""
import fcntl
import functools
import hashlib
import inspect
import json
import marshal
import operator
import os
import pickle
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

MAGIC = b"LPLB-plan-v1\0"
ENTRY = b"LPLB-cache-v1\0"
_MODE = None
_STATE = None

def _pack_tables(plan, seen_storage=None):
    if plan is None:
        return None
    if not isinstance(plan, dict):
        raise TypeError("unexpected presolve result")
    obj = plan["tables"]
    fields = {}
    seen_storage = set() if seen_storage is None else seen_storage
    for name, value in vars(obj).items():
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu" or value.layout != torch.strided or value.requires_grad or value.is_conj() or value.is_neg():
                raise TypeError("unsupported tensor")
            # Current LayerTables own contiguous, dense CPU fields. Preserve other
            # layouts and storage aliases through the original torch transport.
            if not value.is_contiguous() or value.storage_offset() != 0:
                raise TypeError("view storage")
            if value.numel():
                ident = value.untyped_storage().data_ptr()
                if ident in seen_storage:
                    raise TypeError("shared tensor storage")
                seen_storage.add(ident)
            fields[name] = (True, value.numpy())
        else:
            fields[name] = (False, value)
    result = dict(plan)
    result["tables"] = type(obj), fields
    return result

def _unpack_tables(plan, table_cls=None):
    if plan is None:
        return None
    cls, fields = plan["tables"]
    if table_cls is not None:
        if cls is not table_cls:
            raise TypeError("foreign LayerTables")
        cls = table_cls
    obj = cls.__new__(cls)
    for name, (is_tensor, value) in fields.items():
        object.__setattr__(obj, name, torch.from_numpy(value) if is_tensor else value)
    result = dict(plan)
    result["tables"] = obj
    return result

def encode_packet(packet):
    """Convert a complete 8-field worker plan into one byte transport."""
    if packet is None:
        return packet
    try:
        if type(packet) not in (tuple, list):
            return packet
        rows = []
        seen_storage = set()
        for row in packet:
            if type(row) not in (tuple, list) or len(row) != 8:
                return packet
            rows.append(type(row)((*row[:-1], _pack_tables(row[-1], seen_storage))))
        return MAGIC + pickle.dumps(type(packet)(rows), protocol=5)
    except Exception:
        # The normal path accepts richer/future objects with no schema migration.
        return packet

def decode_packet(payload, table_cls=None):
    if not isinstance(payload, bytes) or not payload.startswith(MAGIC):
        return payload
    rows = pickle.loads(payload[len(MAGIC):])
    result = []
    for row in rows:
        try:
            restored = _unpack_tables(row[-1], table_cls)
        except Exception:
            # Keep ordinary EPLB data; no presolve requests an exact main rebuild.
            restored = None
        result.append(type(row)((*row[:-1], restored)))
    return type(rows)(result)

@functools.lru_cache(maxsize=32)
def _callable_stamp(fn):
    original = inspect.unwrap(fn)
    code = getattr(original, "__code__", None)
    if code is None:
        raise TypeError("unspecified presolve implementation")
    # The service always supplies the same fixed Python function. Closure state
    # in an arbitrary wrapper is not presumed equivalent across processes.
    if original.__closure__:
        raise TypeError("use functools.wraps on wrappers around the pure original")
    return (original.__module__, original.__qualname__, hashlib.sha256(marshal.dumps(code)).hexdigest())

def content_key(fn, global_map, log2phy, heat, dikin_iters):
    base = ("lplb-presolve/2/forced-live-no-static-ratio-v1", _callable_stamp(fn), operator.index(dikin_iters), torch.__version__,
            str(torch.get_default_dtype()), torch.get_float32_matmul_precision(),
            torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
            torch.backends.mkldnn.enabled, torch.get_num_interop_threads(),
            torch.is_autocast_enabled("cpu"), str(torch.get_autocast_dtype("cpu")),
            str(torch.get_default_device()), torch.is_inference_mode_enabled())
    h=hashlib.sha256()
    def add(buf):
        h.update(struct.pack("<Q",len(buf)))
        h.update(buf)
    add(repr(base).encode())
    for t in (global_map, log2phy, heat):
        if not isinstance(t, torch.Tensor) or t.device.type!="cpu" or t.layout!=torch.strided or t.requires_grad or t.is_neg() or t.is_conj():
            raise TypeError("cache accepts CPU strided inputs")
        add(repr((str(t.dtype),tuple(t.shape),tuple(t.stride()),t.storage_offset())).encode())
        add(t.detach().contiguous().numpy().tobytes(order="C"))
    return h.hexdigest()

def _cached_value(path, key):
    raw = path.read_bytes()
    prefix = ENTRY+bytes.fromhex(key)
    if len(raw)<len(prefix)+32 or not raw.startswith(prefix):
        raise ValueError("cache header")
    checksum=raw[len(prefix):len(prefix)+32]
    body=raw[len(prefix)+32:]
    if hashlib.sha256(body).digest()!=checksum:
        raise ValueError("cache checksum")
    return _unpack_tables(pickle.loads(body))

def _publish(path,key,result):
    body=pickle.dumps(_pack_tables(result),protocol=5)
    raw=ENTRY+bytes.fromhex(key)+hashlib.sha256(body).digest()+body
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".publish-")
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(raw)
        os.replace(tmp,path)
    finally:
        try:os.unlink(tmp)
        except FileNotFoundError:pass

class SharedPresolve:
    def __init__(self, cache_root, audit=None, timeout_s=5.0, previous_roots=()):
        self.root=Path(cache_root)
        self.previous_roots=tuple(Path(p) for p in previous_roots)
        self.audit=audit
        self.timeout_s=float(timeout_s)
    def solve(self,fn,global_map,log2phy,heat,dikin_iters):
        args=(global_map,log2phy,heat,dikin_iters)
        key=None
        wait_ns=0
        def record(event,physical,reason=None,source=None):
            if self.audit is not None:
                self.audit(dict(event=event, key=key, physical_calls=physical, wait_ns=wait_ns, reason=reason, source_generation=source))
        def direct(reason):
            try:return fn(*args)
            finally:record("fallback",1,reason)
        try:
            key=content_key(fn,*args)
            self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
            path=self.root/(key+".bin")
            lockpath=self.root/(key+".lock")
            try:
                result=_cached_value(path,key)
            except (OSError,ValueError,TypeError,EOFError,pickle.UnpicklingError):
                pass
            else:
                record("hit",0,source=self.root.name)
                return result
            lock=lockpath.open("a+b")
        except Exception as exc:
            return direct(type(exc).__name__)
        with lock:
            start=time.monotonic_ns()
            while True:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    wait_ns=time.monotonic_ns()-start
                    if wait_ns>=self.timeout_s*1e9:
                        return direct("lock_timeout")
                    time.sleep(.001)
                except OSError as exc:
                    return direct(type(exc).__name__)
            wait_ns=time.monotonic_ns()-start
            try:
                result=_cached_value(path,key)
            except Exception:
                pass
            else:
                record("hit",0,source=self.root.name)
                return result
            for previous in self.previous_roots:
                older=previous/path.name
                try:
                    result=_cached_value(older,key)
                except Exception:
                    continue
                # Both generations live in the run's private tmpfs. Link an
                # immutable entry so a repeatedly equal key survives rotation.
                try:
                    os.link(older,path)
                except OSError:
                    pass
                record("hit",0,"prior_generation",previous.name)
                return result
            try:
                result=fn(*args)
            except BaseException:
                record("miss",1,"solver_exception")
                raise
            if result is None:
                record("miss",1,"solver_returned_none")
                return result
            try:
                _publish(path,key,result)
            except Exception as exc:
                record("miss",1,"publish_"+type(exc).__name__)
            else:
                record("miss",1)
            return result

def _configuration():
    global _MODE
    if _MODE is None:
        _MODE=json.loads(Path(__file__).with_name("compact-config.json").read_text())
    return _MODE

def _retire_generations(root, cycle):
    import shutil
    for entry in root.iterdir():
        if entry.name.startswith(".retired-"):
            # An earlier drainer may have crashed after rename. Only independently
            # collect sufficiently old trash; concurrent cleanup is harmless.
            try:
                if time.time()-entry.stat().st_mtime>60:
                    shutil.rmtree(entry,ignore_errors=True)
            except FileNotFoundError:
                pass
            continue
        if not entry.name.startswith("gen-") or not entry.name[4:].isdigit():
            continue
        if int(entry.name[4:])>=cycle-2:
            continue
        retired=root/f".retired-{os.getpid()}-{time.monotonic_ns()}"
        try:entry.rename(retired)
        except FileNotFoundError:continue
        shutil.rmtree(retired,ignore_errors=True)

def begin_cycle(rank):
    global _STATE
    old_cycle=0 if _STATE is None or _STATE["pid"]!=os.getpid() else _STATE["cycle"]
    _STATE=dict(pid=os.getpid(),rank=int(rank),cycle=old_cycle+1,layer=None,events=[],cache=None)
    conf=_configuration()
    if conf["mode"]!="reuse":
        return
    try:
        root=Path(conf["cache_root"])
        _retire_generations(root,_STATE["cycle"])
        generation=root/f'gen-{_STATE["cycle"]}'
        generation.mkdir(mode=0o700,exist_ok=True)
        previous=[root/f"gen-{n}" for n in range(_STATE["cycle"]-1,max(0,_STATE["cycle"]-3),-1)]
        _STATE["cache"]=SharedPresolve(generation,_record,previous_roots=previous)
    except OSError as exc:
        _STATE["cache_error"]=type(exc).__name__

def _record(event):
    _STATE["events"].append(dict(layer=_STATE["layer"],**event))

def solve_layer(layer_id,fn,*args):
    _STATE["layer"]=int(layer_id)
    cache=_STATE["cache"]
    if cache is None:
        try:return fn(*args)
        finally:_record(dict(event="fallback",key=None,physical_calls=1,wait_ns=0,
                             reason=_STATE.get("cache_error","cache_not_ready")))
    return cache.solve(fn,*args)

def encode_result(packet):
    wire=encode_packet(packet)
    _STATE["codec"]="bytes" if isinstance(wire,bytes) and wire.startswith(MAGIC) else "original"
    _STATE["bytes"]=len(wire) if _STATE["codec"]=="bytes" else None
    _STATE["layers"]=len(packet) if isinstance(packet,(tuple,list)) else None
    return wire

def finish_cycle():
    conf=_configuration()
    report={k:v for k,v in _STATE.items() if k not in ("cache","layer")}
    report["mode"]=conf["mode"]
    report["physical_calls"]=sum(e["physical_calls"] for e in _STATE["events"]) if conf["mode"]=="reuse" else None
    directory=Path(conf["audit_dir"])
    try:
        with (directory/f'r{_STATE["rank"]}-p{os.getpid()}.jsonl').open("a") as stream:
            stream.write(json.dumps(report,separators=(",",":"))+"\n")
    except OSError:
        # The plan has already been queued; evidence failures must not halt EPLB.
        pass
