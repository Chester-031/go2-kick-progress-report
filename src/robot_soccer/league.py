"""When the learning policy replaces the best policy.

The 2v2 trainer keeps one opponent, the best policy so far, which plays
blue in the versus-best slots (``team_adr``).  Match episodes there start
symmetric, so a policy of equal strength scores 0.5 on average (win 1,
draw 0.5, loss 0).  ``BestPolicyGate`` keeps the scores of the last
``window`` matches against the current best policy; once the window is
full and its mean reaches ``threshold``, the learner has beaten the best
policy and becomes it (the trainer copies the weights and calls
``promote``).  Promotion starts a new generation: matches that began
against an older best policy are ignored.

With the default 400-match window, a learner no better than the best
policy reaches 0.55 only by chance (about 2 standard errors), so the best
policy changes when the learner is really stronger, and keeps changing as
long as the learner keeps improving.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping

import torch

from .team_adr import MATCH


def match_scores(episodes: Mapping[str, torch.Tensor], generation: int) -> list[float]:
    """Red's score in each finished match against best policy
    ``generation``: 1 win, 0.5 draw (timeout or ball out), 0 loss."""

    if not episodes:
        return []
    rows = (episodes["kind"] == MATCH) & (episodes["opponent_generation"] == generation)
    score = 0.5 + 0.5 * episodes["red_goal"].float() - 0.5 * episodes["blue_goal"].float()
    return score[rows].tolist()


class BestPolicyGate:
    """Rolling match record against the current best policy."""

    def __init__(self, *, window: int = 400, threshold: float = 0.55) -> None:
        if window < 1 or not 0.5 <= threshold <= 1.0:
            raise ValueError("need window >= 1 and 0.5 <= threshold <= 1")
        self.window = int(window)
        self.threshold = float(threshold)
        self.generation = 0
        self._scores: deque[float] = deque(maxlen=self.window)
        self._period: list[float] = []

    def record(self, episodes: Mapping[str, torch.Tensor]) -> None:
        scores = match_scores(episodes, self.generation)
        self._scores.extend(scores)
        self._period.extend(scores)

    def mean(self) -> float | None:
        return sum(self._scores) / len(self._scores) if self._scores else None

    def ready(self) -> bool:
        """Whether the learner has beaten the best policy."""

        mean = self.mean()
        return len(self._scores) == self.window and mean is not None and mean >= self.threshold

    def promote(self) -> int:
        """Start the next generation (the learner is now the best policy)."""

        self.generation += 1
        self._scores.clear()
        return self.generation

    def take_period_metrics(self) -> dict[str, Any]:
        period = self._period
        self._period = []
        return {
            "generation": self.generation,
            "matches": len(period),
            "wins": sum(1 for score in period if score == 1.0),
            "draws": sum(1 for score in period if score == 0.5),
            "losses": sum(1 for score in period if score == 0.0),
            "window_matches": len(self._scores),
            "window_score": self.mean(),
        }

    def state_dict(self) -> dict[str, Any]:
        return {"generation": self.generation, "scores": list(self._scores)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.generation = int(state["generation"])
        self._scores = deque(state["scores"], maxlen=self.window)
