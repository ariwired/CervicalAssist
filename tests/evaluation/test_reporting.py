"""Testes dos formatos numéricos e da conferência de números do relatório."""

from __future__ import annotations

from cervicalassist.evaluation import reporting


def test_formats_follow_declared_rounding():
    assert reporting.pct(0.73469) == "73,47%"
    assert reporting.pp(-0.0612) == "-6,12 p.p."
    assert reporting.ratio(0.83817) == "0,838"
    assert reporting.pvalue(0.0002) == "< 0,001"
    assert reporting.pvalue(0.1410) == "0,141"
    assert reporting.count(147.0) == "147"
    assert reporting.pct(None) == "—"
    assert reporting.with_ci({"value": 0.5, "ci_low": 0.4, "ci_high": 0.6}) == "50,00% (40,00% a 60,00%)"


def test_candidates_cover_percent_ratio_and_integers():
    assert {"73,47", "0,735"} <= reporting.candidate_strings(0.73469)
    assert {"147", "14700,00"} <= reporting.candidate_strings(147.0)
    assert "95" in reporting.candidate_strings(0.95)
    assert "6,12" in reporting.candidate_strings(-0.0612)


def test_unmatched_numbers_ignores_code_dates_links_and_model_names():
    candidates = reporting.candidate_strings(0.73469) | reporting.candidate_strings(147.0)
    text = (
        "O ResNet50 e o ViT-B/16 tiveram 73,47% em 147 células, em 16/11/2026, commit `ab12cd34`, "
        "figura ![x](../outputs/figura_2.png). p < 0,001."
    )
    assert reporting.unmatched_numbers(text, candidates | {"0,001"}) == []
    assert reporting.unmatched_numbers("valor de 12,34%", candidates) == ["12,34"]


def test_ledger_candidates_read_entries_tables_and_parameters(tmp_path):
    (tmp_path / "x.json").write_text(
        '{"analysis": "x", "entries": [{"dataset": "d", "classifier": "c", "metric": "m", "value": 0.25}], '
        '"tables": {"t": [1, 2]}, "parameters": {"seed": 7}}',
        encoding="utf-8",
    )
    ledgers = reporting.Ledgers(tmp_path)
    assert ledgers.value("x", "d", "c", "m") == 0.25
    assert ledgers.value("x", "d", "c", "outra") is None
    candidates = reporting.ledger_candidates(ledgers)
    assert {"25,00", "0,250", "7", "2"} <= candidates
