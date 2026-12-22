"""Mede a latência e a memória do motor de inferência, com e sem mapas, em CPU e GPU."""

from __future__ import annotations

import argparse
import io
import platform
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image

from cervicalassist.evaluation.batch_inference import set_deterministic
from cervicalassist.evaluation.ledger import Ledger
from cervicalassist.inference import InferenceEngine

WARMUP = 20
RUNS = 200
SEED = 20261116


def sample_image() -> bytes:
    """Imagem sintética de 200 por 180 pixels, igual em todas as execuções."""
    rng = np.random.default_rng(SEED)
    pixels = rng.integers(120, 230, (180, 200, 3), dtype=np.uint8)
    pixels[60:120, 70:130] = rng.integers(30, 90, (60, 60, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def flatten(timings: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Achata os tempos aninhados em nomes separados por ponto."""
    out: dict[str, float] = {}
    for key, value in timings.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = float(value)
    return out


def peak_memory_mb(device: str) -> float:
    """Pico de memória em MiB: da GPU ou, na CPU, do processo."""
    if device == "cuda":
        return float(torch.cuda.max_memory_allocated() / 2**20)
    try:
        import psutil

        return (
            float(psutil.Process().memory_info().peak_wset / 2**20)
            if hasattr(psutil.Process().memory_info(), "peak_wset")
            else float(psutil.Process().memory_info().rss / 2**20)
        )
    except ImportError:
        return float("nan")


def hardware() -> dict[str, str]:
    """Processador, sistema, GPU e número de threads."""
    info = {
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "torch_threads": str(torch.get_num_threads()),
    }
    info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sem GPU"
    return info


def run(engine: InferenceEngine, content: bytes, xai: bool, warmup: int, runs: int) -> list[dict[str, float]]:
    """Executa o aquecimento e devolve os tempos de cada repetição medida."""
    for _ in range(warmup):
        engine.predict(content, generate_xai=xai)
    if engine.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        result = engine.predict(content, generate_xai=xai)
        stages = flatten(result["metadata"]["timings_ms"])
        stages["wall"] = (time.perf_counter() - started) * 1000
        samples.append(stages)
    return samples


def main() -> int:
    """Mede cada dispositivo e grava performance_latency.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--devices", default="cpu,cuda")
    args = parser.parse_args()

    set_deterministic(SEED)
    content = sample_image()
    ledger = Ledger("performance_latency")
    ledger.parameters = {"warmup": args.warmup, "runs": args.runs, "seed": SEED, "image_size": "200x180"}
    ledger.tables["hardware"] = hardware()
    for device in args.devices.split(","):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        engine = InferenceEngine(device=device)
        for xai in (False, True):
            config = "com_xai" if xai else "sem_xai"
            samples = run(engine, content, xai, args.warmup, args.runs)
            stages = sorted({k for s in samples for k in s})
            for stage in stages:
                values = np.asarray([s[stage] for s in samples if stage in s], dtype=np.float64)
                name = "total" if stage == "total" else stage
                for label, value in (
                    ("p50", np.percentile(values, 50)),
                    ("p95", np.percentile(values, 95)),
                    ("max", values.max()),
                ):
                    ledger.add_value(device, config, f"{name}_ms_{label}", float(value), n_cells=int(values.size))
            ledger.add_value(device, config, "peak_memory_mb", peak_memory_mb(device))
            print(device, config, "p50 total", np.percentile([s["total"] for s in samples], 50))
        del engine
        if device == "cuda":
            torch.cuda.empty_cache()
    print("gravado em", ledger.write())
    return 0


if __name__ == "__main__":
    sys.exit(main())
