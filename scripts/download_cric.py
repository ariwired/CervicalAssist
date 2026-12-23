"""Baixa a coleção CRIC Cervix do figshare e confere o MD5 de cada arquivo."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

from cervicalassist.evaluation.batch_inference import datasets_root

API = "https://api.figshare.com/v2"
COLLECTION = 4960286
USER_AGENT = "cric-downloader"


def fetch_json(url: str) -> object:
    """Lê uma resposta JSON da API do figshare, com até cinco tentativas."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except OSError:
            time.sleep(2 * (attempt + 1))
    raise OSError(f"could not fetch {url}")


def md5_file(path: Path) -> str:
    """MD5 de um arquivo, lido em blocos."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path, expected_md5: str | None) -> bool:
    """Baixa um arquivo e confere o MD5; devolve False se a cópia local já estava correta."""
    if target.is_file() and (not expected_md5 or md5_file(target) == expected_md5):
        return False
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                target.write_bytes(response.read())
            if not expected_md5 or md5_file(target) == expected_md5:
                return True
        except OSError:
            pass
        time.sleep(2 * (attempt + 1))
    raise OSError(f"could not download {url}")


def main() -> int:
    """Baixa imagens e classificações e grava o índice dos arquivos."""
    root = datasets_root() / "CRIC"
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    articles: list[dict] = []
    page = 1
    while True:
        batch = fetch_json(f"{API}/collections/{COLLECTION}/articles?page_size=100&page={page}")
        assert isinstance(batch, list)
        if not batch:
            break
        articles.extend(batch)
        page += 1
    print(len(articles), "itens na coleção")
    index = []
    for i, article in enumerate(articles):
        detail = fetch_json(f"{API}/articles/{article['id']}")
        assert isinstance(detail, dict)
        is_classification = article["title"] == "CRIC Cervix Classification"
        for f in detail["files"]:
            target = (root if is_classification else images) / f["name"]
            download(f["download_url"], target, f.get("computed_md5"))
            index.append(
                {
                    "article_id": article["id"],
                    "title": article["title"],
                    "doi": article["doi"],
                    "file": target.relative_to(root).as_posix(),
                    "md5": f.get("computed_md5"),
                    "size": f["size"],
                }
            )
        if (i + 1) % 50 == 0:
            print(i + 1, "itens processados")
    (root / "figshare_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print("concluído:", len(index), "arquivos em", root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
