from __future__ import annotations

import re

from ..domain import OpinionOutcome


class EmbeddedScorePlaceholder:
    """Test scorer with the interface intended for the future LaBSE scorer."""

    _score_pattern = re.compile(r"\[stance=(-?\d+(?:\.\d+)?)\]")

    def score(self, text: str, issue: str) -> float:
        match = self._score_pattern.search(text)
        if not match:
            raise ValueError("the deterministic response does not contain a stance score")
        return max(-1.0, min(1.0, float(match.group(1))))


def classify_outcome(
    before: float,
    after: float,
    encountered_mean: float,
    tolerance: float = 0.01,
) -> OpinionOutcome:
    movement = abs(after - before)
    if movement <= tolerance:
        return OpinionOutcome.NO_CHANGE
    old_distance = abs(before - encountered_mean)
    new_distance = abs(after - encountered_mean)
    if new_distance < old_distance:
        return OpinionOutcome.ASSIMILATION
    return OpinionOutcome.CONTRAST

