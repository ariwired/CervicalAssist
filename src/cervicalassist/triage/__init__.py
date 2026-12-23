"""Política que ordena a fila de revisão."""

from .policy import PRIORITY_ORDER, TriageDecision, TriagePolicy, load_policy

__all__ = ["PRIORITY_ORDER", "TriageDecision", "TriagePolicy", "load_policy"]
