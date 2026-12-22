"""Executa os testes do backend e da interface e registra cobertura e acessibilidade."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cervicalassist.config.paths import REPO_ROOT
from cervicalassist.evaluation.ledger import Ledger

WORK = REPO_ROOT / "outputs" / "tmp"
FRONTEND = REPO_ROOT / "frontend"
ACCESSIBILITY = WORK / "axe.json"


def junit_counts(path: Path) -> dict[str, int]:
    """Totais de testes, falhas, erros e ignorados de um relatório JUnit."""
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        for key in totals:
            totals[key] += int(suite.get(key, 0))
    return totals


def run(command: list[str], cwd: Path) -> int:
    """Executa um comando na pasta dada e devolve o código de saída."""
    shell = sys.platform == "win32" and command[0] in ("npx", "npm")
    return subprocess.run(command, cwd=cwd, shell=shell, check=False).returncode


def main() -> int:
    """Executa pytest, vitest e Playwright com axe e grava engineering_quality.json."""
    WORK.mkdir(parents=True, exist_ok=True)
    ledger = Ledger("engineering_quality")

    junit = WORK / "pytest.xml"
    coverage = WORK / "coverage.json"
    run(
        [sys.executable, "-m", "pytest", "-q", "--cov", f"--cov-report=json:{coverage}", f"--junitxml={junit}"],
        REPO_ROOT,
    )
    totals = junit_counts(junit)
    failed = totals["failures"] + totals["errors"]
    ledger.add_value("backend", "pytest", "passed", float(totals["tests"] - failed - totals["skipped"]))
    ledger.add_value("backend", "pytest", "failed", float(failed))
    ledger.add_value("backend", "pytest", "skipped", float(totals["skipped"]))
    report = json.loads(coverage.read_text(encoding="utf-8"))
    ledger.add_value("backend", "coverage", "line_rate", report["totals"]["percent_covered"] / 100)
    by_module: dict[str, list[int]] = {}
    for file, data in report["files"].items():
        parts = Path(file).as_posix().split("/")
        module = parts[parts.index("cervicalassist") + 1] if "cervicalassist" in parts else file
        acc = by_module.setdefault(module, [0, 0])
        acc[0] += data["summary"]["covered_lines"]
        acc[1] += data["summary"]["num_statements"]
    for module, (covered, statements) in sorted(by_module.items()):
        ledger.add_value("backend", f"coverage:{module}", "line_rate", covered / statements if statements else 1.0)

    vitest = WORK / "vitest.json"
    run(["npx", "vitest", "run", "--reporter=json", f"--outputFile={vitest}"], FRONTEND)
    data = json.loads(vitest.read_text(encoding="utf-8"))
    ledger.add_value("frontend", "vitest", "passed", float(data["numPassedTests"]))
    ledger.add_value("frontend", "vitest", "failed", float(data["numFailedTests"]))

    playwright = WORK / "playwright.json"
    if ACCESSIBILITY.exists():
        ACCESSIBILITY.unlink()
    with open(playwright, "w", encoding="utf-8") as out:
        subprocess.run(
            "npx playwright test --reporter=json"
            if sys.platform == "win32"
            else ["npx", "playwright", "test", "--reporter=json"],
            cwd=FRONTEND,
            shell=sys.platform == "win32",
            stdout=out,
            check=False,
            env={**__import__("os").environ, "AXE_REPORT": str(ACCESSIBILITY)},
        )
    stats = json.loads(playwright.read_text(encoding="utf-8"))["stats"]
    ledger.add_value("frontend", "playwright", "passed", float(stats["expected"]))
    ledger.add_value("frontend", "playwright", "failed", float(stats["unexpected"]))
    pages = (
        [json.loads(line) for line in ACCESSIBILITY.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ACCESSIBILITY.exists()
        else []
    )
    ledger.add_value("frontend", "axe", "pages_checked", float(len(pages)))
    ledger.add_value("frontend", "axe", "serious_or_critical", float(sum(p["serious_or_critical"] for p in pages)))
    ledger.add_value("frontend", "axe", "minor_or_moderate", float(sum(p["minor_or_moderate"] for p in pages)))
    ledger.tables["axe_pages"] = pages
    print("gravado em", ledger.write())
    return 0


if __name__ == "__main__":
    sys.exit(main())
