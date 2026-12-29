"""Tool-agnostic raw-dataset store + out-of-repo caches.

Datasets are stored **once, in their original form**, under
``datasets/<task>/`` (e.g. ``datasets/gsm8k/main/test-00000-of-00001.parquet``)
— the same files the modelscope/huggingface repo contains. Test tools do
whatever processing they need at test time; **processed artifacts never
land inside the repo** — they go under the veriflow cache dir
(``~/.cache/veriflow`` by default, overridable via ``$VERIFLOW_CACHE_DIR``)::

    ~/.cache/veriflow/
    ├── evalscope/    # evalscope --dataset-dir (arrow re-saves / multimodal
    │                 #   image snapshots — only used by the remote fallback)
    ├── perf/         # perf corpora derived from raw parquet
    └── downloads/    # temp area while installing a raw snapshot

Raw snapshots keep the hub layout (``<subset>/<split>-*.parquet``), which
HF ``datasets.load_dataset(path, name=<subset>, split=<split>)`` maps
correctly — exactly how evalscope loads a local dataset_id — so a raw
store dir is passed straight through as a *local* dataset_id with zero
re-processing and zero network (evalscope never re-caches local paths).

Perf corpora: evalscope perf reads prompt sources from JSONL/JSON/CSV
files (the ``openqa`` plugin reads ``item['question']`` per line). When
the configured ``dataset_path`` points at raw parquet instead, we derive
a JSONL (all columns preserved) into the out-of-repo cache and hand that
to the tool.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import shutil
from typing import Optional

logger = logging.getLogger(__name__)

# In-repo root holding the original dataset files (one dir per task).
RAW_DATASETS_DIR = "datasets"

# File extensions that mark a dir as a valid raw dataset store.
_DATA_EXTS = (".parquet", ".json", ".jsonl", ".csv", ".tsv")


def veriflow_cache_dir() -> str:
    """Out-of-repo cache root: ``$VERIFLOW_CACHE_DIR`` or ``~/.cache/veriflow``."""
    cache = os.environ.get("VERIFLOW_CACHE_DIR") or os.path.expanduser(
        os.path.join("~", ".cache", "veriflow"))
    os.makedirs(cache, exist_ok=True)
    return cache


def raw_store_dir(task: str) -> str:
    """In-repo raw-dataset dir for one task (``datasets/<task>``)."""
    return os.path.join(RAW_DATASETS_DIR, task)


def raw_store_task_of(dataset_path: str) -> Optional[str]:
    """Task name when ``dataset_path`` refers to a raw-store dir.

    ``datasets/gsm8k`` -> ``"gsm8k"``; anything else (a data file like
    ``datasets/x.jsonl``, a deeper path, an absolute path) -> None. Used
    both by perf-corpus resolution and by the ``--download-dataset`` CLI
    command, so "a raw-store reference" has a single definition.
    """
    if not dataset_path:
        return None
    norm = os.path.normpath(dataset_path)
    if os.path.dirname(norm) != RAW_DATASETS_DIR:
        return None
    task = os.path.basename(norm)
    if not task or task == "." or norm.lower().endswith(_DATA_EXTS):
        return None
    return task


def _has_data_files(path: str) -> bool:
    """True when ``path`` contains at least one data file (not just READMEs)."""
    for root, _dirs, files in os.walk(path):
        for f in files:
            if f.lower().endswith(_DATA_EXTS):
                return True
    return False


class _LoggingGuard:
    """Undo library logging hijacks around a lazy import.

    Importing evalscope/modelscope replaces the root logger's handlers
    (own stderr handler + format), which would garble every veriflow log
    line emitted after the first import. Enter/exit around the import
    keeps our configured handlers intact.
    """

    def __enter__(self):
        root = logging.getLogger()
        self._handlers = root.handlers[:]
        self._level = root.level
        return self

    def __exit__(self, *exc):
        root = logging.getLogger()
        for handler in root.handlers[:]:
            root.removeHandler(handler)
        for handler in self._handlers:
            root.addHandler(handler)
        root.setLevel(self._level)
        return False


def default_repo_id(task: str) -> Optional[str]:
    """The evalscope benchmark's default dataset repo id (e.g. AI-ModelScope/gsm8k).

    Returns None when evalscope isn't importable or the task isn't registered.
    """
    try:
        with _LoggingGuard():
            from evalscope.api.registry import BENCHMARK_REGISTRY
    except ImportError:
        return None
    try:
        meta = BENCHMARK_REGISTRY.get(task)
    except Exception:
        return None
    if isinstance(meta, dict):
        return meta.get("dataset_id")
    return getattr(meta, "dataset_id", None)


def _install_snapshot(repo_id: str, snapshot_root: str, dest_dir: str) -> None:
    """Move the downloaded snapshot's files into ``dest_dir`` (raw store)."""
    os.makedirs(dest_dir, exist_ok=True)
    for name in os.listdir(snapshot_root):
        src = os.path.join(snapshot_root, name)
        dst = os.path.join(dest_dir, name)
        if os.path.exists(dst):
            if os.path.isdir(dst) and os.path.isdir(src):
                shutil.rmtree(dst)
            else:
                os.remove(dst)
        shutil.move(src, dst)


def download_raw_snapshot(repo_id: str, task: str) -> Optional[str]:
    """Download the original repo files of ``repo_id`` into ``datasets/<task>/``.

    Downloads to the out-of-repo cache first, then moves the snapshot
    contents into the raw store. Returns the store path, or None on
    failure (missing modelscope, network error, ...) — callers fall back
    to the tool's own remote handling.
    """
    try:
        with _LoggingGuard():
            from modelscope import dataset_snapshot_download
    except ImportError:
        logger.warning("[dataset_store] modelscope not installed; cannot "
                       "download raw dataset %s", repo_id)
        return None
    tmp_cache = os.path.join(veriflow_cache_dir(), "downloads", task)
    os.makedirs(tmp_cache, exist_ok=True)
    try:
        logger.info("[dataset_store] downloading raw dataset '%s' -> datasets/%s "
                    "(first use only; cached afterwards)", repo_id, task)
        snapshot_root = dataset_snapshot_download(repo_id, cache_dir=tmp_cache)
    except Exception as e:
        logger.warning("[dataset_store] raw snapshot download failed for %s: %s",
                       repo_id, e)
        return None
    dest = raw_store_dir(task)
    try:
        _install_snapshot(repo_id, snapshot_root, dest)
    except Exception as e:
        logger.warning("[dataset_store] failed installing snapshot of %s into %s: %s",
                       repo_id, dest, e)
        return None
    if _has_data_files(dest):
        return dest
    logger.warning("[dataset_store] snapshot of %s installed at %s but contains no "
                   "data files", repo_id, dest)
    return None


def ensure_raw_dataset(task: str, repo_id: Optional[str] = None,
                       download: bool = True,
                       force: bool = False) -> tuple[Optional[str], str]:
    """Resolve the *local raw* source for one evalscope task.

    Resolution order:
    1. ``datasets/<task>/`` already seeded with data files -> use it;
    2. explicit ``repo_id`` (from ``modelscope_dataset_id``) or the
       benchmark registry's default repo -> download the raw snapshot
       into the store (skipped, reported as a plan, when ``download=False``
       — keeps ``--dry-run`` side-effect free);
    3. nothing resolvable -> (None, note) and the caller lets evalscope
       use its built-in remote default (arrow cache under the out-of-repo
       ``--dataset-dir``).

    ``force=True`` removes an existing store first (fixes a partial store
    that happens to contain a data file and would otherwise never be
    re-downloaded; also refreshes to the repo's latest revision).

    Returns ``(local_path_or_None, human_note)``.
    """
    store = raw_store_dir(task)
    if force and os.path.isdir(store):
        logger.info("[dataset_store] --force: removing existing store %s", store)
        shutil.rmtree(store)
    if _has_data_files(store):
        if repo_id:
            return store, (f"raw store (existing): {store} — shadows repo id "
                           f"'{repo_id}'; delete the store to re-download")
        return store, f"raw store (existing): {store}"

    repo = repo_id or default_repo_id(task)
    if repo:
        if not download:
            return None, (f"raw store missing; would download '{repo}' into "
                          f"{store} on first run")
        path = download_raw_snapshot(repo, task)
        if path:
            return path, f"raw store (downloaded from '{repo}'): {path}"
        return None, (f"raw snapshot download from '{repo}' failed; falling "
                      "back to evalscope built-in remote dataset id")
    return None, (f"no local raw store at {store} and no repo id known for "
                  "task; using evalscope built-in remote dataset id")


# ---------------------------------------------------------------------- #
# perf corpus derivation
# ---------------------------------------------------------------------- #
def parquet_to_jsonl(parquet_paths: list[str], out_path: str) -> int:
    """Concatenate parquet files into a JSONL (all columns preserved).

    Returns the number of records written.
    """
    import pyarrow.parquet as pq

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for pfile in parquet_paths:
            table = pq.read_table(pfile)
            for record in table.to_pylist():
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count


def _list_parquet(dir_path: str, indent: str = "  ") -> str:
    """Human-readable listing of parquet files under a raw store dir."""
    files = sorted(glob.glob(os.path.join(dir_path, "**", "*.parquet"),
                             recursive=True))
    return "\n".join(f"{indent}{os.path.relpath(f, dir_path)}" for f in files[:20])


def resolve_perf_corpus(dataset_path: str, subset: Optional[str],
                        split: Optional[str],
                        derive: bool = True,
                        download: bool = True) -> tuple[Optional[str], str]:
    """Resolve a perf ``dataset_path`` into a file the perf tool can read.

    - ``.jsonl/.json/.txt/.csv`` file -> used as-is (user-prepared corpus);
    - ``.parquet`` file -> converted to JSONL in the out-of-repo cache
      (regenerated when the source is newer than the cache);
    - directory (a raw store, e.g. ``datasets/gsm8k``) -> needs
      ``subset``/``split``; globs ``<dir>/<subset>/<split>-*.parquet`` (or
      ``<dir>/<split>-*.parquet`` for subset-less layouts), concatenates
      into ``<cache>/perf/<dir>__<subset>__<split>.jsonl``.

    A missing raw-store dir (``datasets/<task>``) is fetched first — the
    store is task-keyed, so the perf path implies the evalscope task name
    (``download=False`` only reports the plan, keeping ``--dry-run``
    side-effect free). Likewise ``derive=False`` never writes the JSONL.

    Returns ``(path_or_None, note)``; the note doubles as the error
    message when the path is None.
    """
    if not dataset_path:
        return None, "no dataset_path; using the perf plugin's default source"
    if not os.path.exists(dataset_path):
        # a raw-store dir that hasn't been fetched yet: datasets/<task> —
        # the basename is the evalscope task name, fetch it now.
        task = raw_store_task_of(dataset_path)
        if task:
            path, note = ensure_raw_dataset(task, download=download)
            if path:
                dataset_path = path
            else:
                return None, note
        else:
            return None, f"dataset_path does not exist: {dataset_path}"

    # Plain corpus files pass straight through.
    if os.path.isfile(dataset_path):
        if dataset_path.lower().endswith(".parquet"):
            stem = os.path.splitext(os.path.basename(dataset_path))[0]
            out = os.path.join(veriflow_cache_dir(), "perf", f"{stem}.jsonl")
            note = f"derived JSONL from parquet (cached at {out})"
            if not derive and not (os.path.exists(out)
                                   and os.path.getmtime(out)
                                   >= os.path.getmtime(dataset_path)):
                return out, note + " [would derive on first run]"
            n = _maybe_regenerate([dataset_path], out)
            return out, f"derived JSONL from parquet ({n} records, {out})"
        return dataset_path, f"corpus file: {dataset_path}"

    # Directory: a raw store — derive from <subset>/<split>-*.parquet.
    if not subset or not split:
        return None, (f"dataset_path '{dataset_path}' is a directory (raw "
                      f"store); set dataset_subset + dataset_split to pick the "
                      f"parquet(s) to derive the corpus from. Available "
                      f"parquet files:\n{_list_parquet(dataset_path)}")
    patterns = [
        os.path.join(dataset_path, subset, f"{split}-*.parquet"),
        os.path.join(dataset_path, subset, f"{split}.parquet"),
        os.path.join(dataset_path, f"{split}-*.parquet"),  # subset-less layout
        os.path.join(dataset_path, f"{split}.parquet"),
    ]
    files: list[str] = []
    for pat in patterns:
        files = sorted(glob.glob(pat))
        if files:
            break
    if not files:
        return None, (f"no parquet matches subset='{subset}' split='{split}' "
                      f"under {dataset_path}. Available parquet files:\n"
                      f"{_list_parquet(dataset_path)}")
    stem = os.path.basename(os.path.normpath(dataset_path))
    out = os.path.join(veriflow_cache_dir(), "perf",
                       f"{stem}__{subset}__{split}.jsonl")
    note = (f"derived JSONL from {len(files)} parquet file(s) (cached at "
            f"{out})")
    if not derive:
        src_newest = max(os.path.getmtime(p) for p in files)
        if not (os.path.exists(out) and os.path.getmtime(out) >= src_newest):
            return out, note + " [would derive on first run]"
    n = _maybe_regenerate(files, out)
    return out, f"derived JSONL from {len(files)} parquet file(s) ({n} records, {out})"


def _maybe_regenerate(parquet_paths: list[str], out_path: str) -> int:
    """Convert parquet -> jsonl unless the cache is already up to date."""
    src_newest = max(os.path.getmtime(p) for p in parquet_paths)
    if os.path.exists(out_path) and os.path.getmtime(out_path) >= src_newest:
        with open(out_path, encoding="utf-8") as f:
            return sum(1 for _ in f)
    logger.info("[dataset_store] deriving perf corpus %s from %s", out_path,
                ", ".join(parquet_paths))
    return parquet_to_jsonl(parquet_paths, out_path)
