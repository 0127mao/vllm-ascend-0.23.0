# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Callable, Iterable
from threading import Condition
from typing import TYPE_CHECKING

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import require_aligned_batch_results

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import MooncakeGetConfig

MooncakeRead = Callable[[list[str], list[list[int]], list[list[int]]], Iterable[int]]
MooncakeGetPolicy = Callable[[MooncakeRead, list[str], list[list[int]], list[list[int]]], list[int]]


class BoundedMooncakeGet:
    """Limit the number of keys in synchronous Store reads across worker threads."""

    def __init__(self, max_inflight_gets: int) -> None:
        self._capacity = max_inflight_gets
        self._available = max_inflight_gets
        self._slots = Condition()

    def __call__(
        self,
        read: MooncakeRead,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> list[int]:
        if len(keys) != len(addrs) or len(keys) != len(sizes):
            raise ValueError("Mooncake GET requires one address and size entry per key")

        results: list[int] = []
        for start in range(0, len(keys), self._capacity):
            end = min(start + self._capacity, len(keys))
            batch = keys[start:end]
            count = len(batch)
            with self._slots:
                while self._available < count:
                    self._slots.wait()
                self._available -= count
            try:
                raw = read(batch, addrs[start:end], sizes[start:end])
                results.extend(require_aligned_batch_results("batch_get_into_multi_buffers", batch, raw))
            finally:
                with self._slots:
                    self._available += count
                    self._slots.notify_all()
        return results


def create_mooncake_get_policy(config: "MooncakeGetConfig") -> MooncakeGetPolicy | None:
    """Resolve the configured read policy. None uses the native batch unchanged."""
    match config.strategy:
        case "original":
            return None
        case "bounded":
            return BoundedMooncakeGet(config.max_inflight_gets)
