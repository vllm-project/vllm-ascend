# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Stage 310P whitelist, bias and minimum-length state for the upstream helper."""

import torch
from vllm.v1.worker.gpu.sample.logit_bias import apply_logit_bias


class LogitBiasState310:
    def __init__(self, max_num_reqs: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        self.device = device
        self._staged: tuple[torch.Tensor, ...] | None = None
        self._min_tokens: dict[int, tuple[int, list[int], bool]] = {}
        self._check_all_masked_rows = False

    def set_min_tokens(self, req_idx, min_len, stop_token_ids, restore_when_all_masked) -> None:
        if stop_token_ids:
            self._min_tokens[req_idx] = (min_len, list(stop_token_ids), restore_when_all_masked)
        else:
            self._min_tokens.pop(req_idx, None)
        self.invalidate()

    def invalidate(self) -> None:
        self._staged = None

    def apply(self, logits, expanded_idx_mapping, allowed_token_ids, logit_bias, positions=None) -> None:
        if self._staged is None:
            allowed_width = max((len(ids) for ids in allowed_token_ids.values()), default=1)
            bias_width = max((len(bias) for bias in logit_bias.values()), default=1)
            stop_width = max((len(ids) for _, ids, _ in self._min_tokens.values()), default=1)
            allowed = torch.zeros((self.max_num_reqs, allowed_width), dtype=torch.int32)
            bias_ids = torch.zeros((self.max_num_reqs, bias_width), dtype=torch.int32)
            biases = torch.zeros((self.max_num_reqs, bias_width), dtype=torch.float32)
            num_allowed = torch.zeros(self.max_num_reqs, dtype=torch.int32)
            num_bias = torch.zeros_like(num_allowed)
            min_lens = torch.zeros_like(num_allowed)
            num_stop = torch.zeros_like(num_allowed)
            restore = torch.zeros_like(num_allowed)
            stop_ids = torch.zeros((self.max_num_reqs, stop_width), dtype=torch.int32)
            for req_idx, ids in allowed_token_ids.items():
                num_allowed[req_idx] = len(ids)
                allowed[req_idx, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
            for req_idx, bias in logit_bias.items():
                num_bias[req_idx] = len(bias)
                bias_ids[req_idx, : len(bias)] = torch.tensor(list(bias), dtype=torch.int32)
                biases[req_idx, : len(bias)] = torch.tensor(list(bias.values()), dtype=torch.float32)
            for req_idx, (min_len, ids, restore_all_masked) in self._min_tokens.items():
                min_lens[req_idx] = min_len
                num_stop[req_idx] = len(ids)
                stop_ids[req_idx, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
                restore[req_idx] = int(restore_all_masked)
            self._check_all_masked_rows = bool(restore.any())
            self._staged = tuple(
                t.to(self.device)
                for t in (num_allowed, allowed, num_bias, bias_ids, biases, min_lens, num_stop, restore, stop_ids)
            )
        num_allowed, allowed, num_bias, bias_ids, biases, min_lens, num_stop, restore, stop_ids = self._staged
        # Positions are unused for batches without minimum-length filtering.
        if positions is None:
            positions = expanded_idx_mapping
        apply_logit_bias(
            logits,
            expanded_idx_mapping,
            positions,
            num_allowed,
            allowed,
            num_bias,
            bias_ids,
            biases,
            min_lens,
            num_stop,
            restore,
            stop_ids,
            check_all_masked_rows=self._check_all_masked_rows,
        )
