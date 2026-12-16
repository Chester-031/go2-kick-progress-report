"""Rolling match records: when the learner replaces the best policy, and
how it does against its evaluation reference.

Matches start symmetric (``team_adr.match_starts``) and evaluation
episodes pick the attacking team at random, so two equally strong policies
score 0.5 on average (red's score: win 1, draw 0.5, loss 0).  A
``MatchRecord`` keeps red's scores in the last ``window`` matches of one
episode kind.  Episodes tag the opponent they started against
(``opponent``); with ``current_opponent_only`` the record ignores episodes
that started against another opponent than the current one.

- ``BestPolicyGate`` (kind ``match``, opponent = best-policy generation):
  once the window is full and its mean reaches ``threshold``, the learner
  has beaten the best policy and becomes it (the trainer copies the
  weights and calls ``promote``, which starts a new generation and an
  empty window).  With a 400-match window, a learner no better than the
  best policy reaches 0.55 only by chance (about 2 standard errors).
- the evaluation record (kind ``eval``): the learner against its
  reference (itself a fixed number of iterations ago, or a frozen
  checkpoint), the training-time practice score; above 0.5 the learner is
  the stronger.  It is not held out: the learner's transitions in these
  matches train it (``team_train``); ``scripts/heldout_eval.py`` scores
  saved checkpoints on matches nothing trained on.  The window carries over when a lagged
  reference advances, and every evaluation match counts: the snapshot
  advances every 50 iterations (1200 steps) and a match lasts up to 1000,
  so dropping matches that straddle an advance would mostly drop long ones
  (draws) and bias the score, while the snapshots on either side differ
  little.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping

import torch

from .team_adr import MATCH


def match_scores(episodes: Mapping[str, torch.Tensor], kind: int, opponent: int | None) -> list[float]:
    """Red's score in each finished episode of ``kind`` that started
    against ``opponent`` (any opponent if None): 1 win, 0.5 draw (timeout or
    ball out), 0 loss."""

    if not episodes:
        return []
    rows = episodes["kind"] == kind
    if opponent is not None:
        rows &= episodes["opponent"] == opponent
    score = 0.5 + 0.5 * episodes["red_goal"].float() - 0.5 * episodes["blue_goal"].float()
    return score[rows].tolist()


class MatchRecord:
    """Red's rolling match score against the current opponent."""

    def __init__(self, *, kind: int, window: int = 400, current_opponent_only: bool) -> None:
        if window < 1:
            raise ValueError("window must be positive")
        self.kind = int(kind)
        self.window = int(window)
        self.current_opponent_only = bool(current_opponent_only)
        self.opponent = 0
        self._scores: deque[float] = deque(maxlen=self.window)
        self._period: list[float] = []

    def record(self, episodes: Mapping[str, torch.Tensor]) -> None:
        scores = match_scores(episodes, self.kind, self.opponent if self.current_opponent_only else None)
        self._scores.extend(scores)
        self._period.extend(scores)

    def set_opponent(self, opponent: int, *, clear: bool) -> None:
        """Play ``opponent`` from now on; ``clear`` empties the window."""

        self.opponent = int(opponent)
        if clear:
            self._scores.clear()

    def mean(self) -> float | None:
        return sum(self._scores) / len(self._scores) if self._scores else None

    def take_period_metrics(self) -> dict[str, Any]:
        period = self._period
        self._period = []
        return {
            "opponent": self.opponent,
            "matches": len(period),
            "wins": sum(1 for score in period if score == 1.0),
            "draws": sum(1 for score in period if score == 0.5),
            "losses": sum(1 for score in period if score == 0.0),
            "window_matches": len(self._scores),
            "window_score": self.mean(),
        }

    def state_dict(self) -> dict[str, Any]:
        return {"opponent": self.opponent, "scores": list(self._scores)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.opponent = int(state["opponent"])
        self._scores = deque(state["scores"], maxlen=self.window)


class BestPolicyGate(MatchRecord):
    """The match record against the best policy; ``opponent`` is its
    generation."""

    def __init__(self, *, window: int = 400, threshold: float = 0.55) -> None:
        if not 0.5 <= threshold <= 1.0:
            raise ValueError("need 0.5 <= threshold <= 1")
        super().__init__(kind=MATCH, window=window, current_opponent_only=True)
        self.threshold = float(threshold)

    @property
    def generation(self) -> int:
        return self.opponent

    def ready(self) -> bool:
        """Whether the learner has beaten the best policy."""

        mean = self.mean()
        return len(self._scores) == self.window and mean is not None and mean >= self.threshold

    def promote(self) -> int:
        """Start the next generation (the learner is now the best policy)."""

        self.set_opponent(self.opponent + 1, clear=True)
        return self.opponent
