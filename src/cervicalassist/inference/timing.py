"""Medição do tempo de cada etapa da análise."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

import torch


class StageClock:
    """Relógio que espera a GPU terminar antes de cada leitura."""

    def __init__(self, device: torch.device):
        self._sync_cuda = device.type == "cuda"

    def now(self) -> float:
        """Instante atual em segundos."""
        if self._sync_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    @contextmanager
    def measure(self, sink: dict, key: str) -> Iterator[None]:
        """Grava em sink[key] a duração do bloco, em milissegundos, mesmo se ele falhar."""
        start = self.now()
        try:
            yield
        finally:
            sink[key] = (self.now() - start) * 1000
