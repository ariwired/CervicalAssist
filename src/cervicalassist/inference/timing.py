"""Cronometragem por etapa do pipeline."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

import torch


class StageClock:
    """Relógio de parede que sincroniza a GPU antes de cada leitura.

    Sem a sincronização, operações CUDA assíncronas fariam o tempo de uma
    etapa aparecer na etapa seguinte.

    Args:
        device: Dispositivo de execução.
    """

    def __init__(self, device: torch.device):
        self._sync_cuda = device.type == "cuda"

    def now(self) -> float:
        """Instante atual em segundos (``perf_counter``)."""
        if self._sync_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    @contextmanager
    def measure(self, sink: dict, key: str) -> Iterator[None]:
        """Grava em ``sink[key]`` a duração do bloco, em milissegundos.

        A duração é registrada mesmo se o bloco lançar exceção.
        """
        start = self.now()
        try:
            yield
        finally:
            sink[key] = (self.now() - start) * 1000
