from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

import torch


class StageClock:
    def __init__(self, device: torch.device):
        self._sync_cuda = device.type == "cuda"

    def now(self) -> float:
        if self._sync_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    @contextmanager
    def measure(self, sink: dict, key: str) -> Iterator[None]:
        start = self.now()
        try:
            yield
        finally:
            sink[key] = (self.now() - start) * 1000
