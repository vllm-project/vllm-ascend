#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping


class LayerwiseSessionTracker:
    """Track backend sessions that may span chunked-prefill steps."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._request_load_entries: dict[str, dict[str, tuple[int, int]]] = {}
        self._pending_put_owners: dict[str, dict[str, tuple[int, int]]] = {}
        self._load_key_owners: dict[str, set[str]] = {}

    @staticmethod
    def _replace_block_entries(
        entries: dict[str, tuple[int, int]],
        replacements: list[tuple[str, tuple[int, int]]],
    ) -> None:
        if not replacements:
            return
        keys_by_position = {position: key for key, position in entries.items()}
        for key, position in replacements:
            old_position = entries.get(key)
            if old_position is not None:
                del keys_by_position[old_position]
            replaced_key = keys_by_position.get(position)
            if replaced_key is not None:
                del entries[replaced_key]
            entries[key] = position
            keys_by_position[position] = key

    def register_put_keys(self, req_id: str, entries: Iterable[tuple[str, int]], group_id: int = 0) -> None:
        """Remember which requests should consume a key after commit succeeds."""
        with self._lock:
            for key, block_index in entries:
                self._pending_put_owners.setdefault(key, {})[req_id] = (group_id, block_index)

    def commit_put_keys(self, keys: Iterable[str]) -> None:
        """Promote committed keys into each owner's future load set."""
        with self._lock:
            updates: dict[str, list[tuple[str, tuple[int, int]]]] = {}
            for key in keys:
                request_entries = self._pending_put_owners.pop(key, {})
                for req_id, block_index in request_entries.items():
                    updates.setdefault(req_id, []).append((key, block_index))
            for req_id, replacements in updates.items():
                entries = self._request_load_entries.setdefault(req_id, {})
                self._replace_block_entries(entries, replacements)

    def revoke_put_keys(self, keys: Iterable[str]) -> None:
        with self._lock:
            for key in keys:
                self._pending_put_owners.pop(key, None)

    def prepare_load_entries(
        self,
        req_id: str,
        current_entries: Iterable[tuple[str, int]],
        group_id: int = 0,
    ) -> list[tuple[str, int]]:
        """Merge current remote hits with keys committed by earlier chunks."""
        with self._lock:
            entries = self._request_load_entries.setdefault(req_id, {})
            self._replace_block_entries(entries, [(key, (group_id, index)) for key, index in current_entries])
            return [(key, index) for key, (group, index) in entries.items() if group == group_id]

    def record_get_result(
        self,
        key: str,
        req_ids: Iterable[str],
        *,
        succeeded: bool,
    ) -> None:
        with self._lock:
            if succeeded:
                self._load_key_owners.setdefault(key, set()).update(req_ids)
            else:
                self._load_key_owners.pop(key, None)

    def record_get_results(self, request_ids_by_key: Mapping[str, set[str]], results: list[int]) -> None:
        """Register the owners for a completed GET batch under one lock."""
        if len(request_ids_by_key) != len(results):
            raise ValueError("GET result count does not match the number of keys")
        with self._lock:
            owners = self._load_key_owners
            for (key, request_ids), result in zip(request_ids_by_key.items(), results, strict=True):
                if result != 0:
                    owners.pop(key, None)
                elif key in owners:
                    owners[key].update(request_ids)
                else:
                    owners[key] = request_ids.copy()

    def release_failed_get_attempts(
        self,
        request_ids_by_key: Mapping[str, Iterable[str]],
    ) -> list[str]:
        """Release only owners involved in a failed get-start attempt."""
        with self._lock:
            keys_to_end: list[str] = []
            for key, req_ids in request_ids_by_key.items():
                owners = self._load_key_owners.get(key)
                if owners is None:
                    keys_to_end.append(key)
                    continue
                owners.difference_update(req_ids)
                if not owners:
                    keys_to_end.append(key)
                    del self._load_key_owners[key]
            return keys_to_end

    def _release_active_owners_locked(self, req_ids: set[str]) -> list[str]:
        keys_to_end: list[str] = []
        for key, owners in list(self._load_key_owners.items()):
            owners.difference_update(req_ids)
            if not owners:
                keys_to_end.append(key)
                del self._load_key_owners[key]
        return keys_to_end

    def release_for_retry(self, req_ids: set[str]) -> list[str]:
        """Release active sessions while retaining request entries for retry."""
        if not req_ids:
            return []
        with self._lock:
            return self._release_active_owners_locked(req_ids)

    def release_terminal(self, req_ids: set[str]) -> list[str]:
        """Release sessions and delete all state owned by terminal requests."""
        if not req_ids:
            return []
        with self._lock:
            keys_to_end = self._release_active_owners_locked(req_ids)
            for req_id in req_ids:
                self._request_load_entries.pop(req_id, None)
            for key, owners in list(self._pending_put_owners.items()):
                for req_id in req_ids:
                    owners.pop(req_id, None)
                if not owners:
                    del self._pending_put_owners[key]
            return keys_to_end
