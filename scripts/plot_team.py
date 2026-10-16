"""Plot a 2v2 run (``robot_soccer.team_train``) from its metrics.

    PYTHONPATH=src python scripts/plot_team.py RUN_DIR OUTPUT.png [--smooth 50]

RUN_DIR holds the run's segment directories (``seg-*``, each with a
``metrics.jsonl``) or is itself one segment.  Later segments win where
iterations overlap.  One figure, six panels: ADR ranges, progress (the
learner's rolling match score against its lagged self and against the best
policy, and the best-policy generation), match results against the lagged
self, self-play and probe goal rates, episode length and falls, and
throughput.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from robot_soccer.team_adr import PARAMETERS  # noqa: E402


def load(run: Path) -> list[dict]:
    files = sorted(run.glob("seg-*/metrics.jsonl")) or [run / "metrics.jsonl"]
    records: dict[int, dict] = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records[record["iteration"]] = record
    return [records[key] for key in sorted(records)]


def smooth(values: list[float | None], window: int) -> list[float]:
    """Trailing mean over ``window`` iterations, skipping missing values."""

    result, recent = [], []
    for value in values:
        if value is not None:
            recent.append(value)
        recent = recent[-window:]
        result.append(sum(recent) / len(recent) if recent else float("nan"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smooth", type=int, default=50)
    args = parser.parse_args()
    records = load(args.run)
    iteration = [record["iteration"] for record in records]
    figure, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)

    axis = axes[0, 0]
    for parameter in PARAMETERS:
        span = parameter.maximum - parameter.minimum
        low = [(record["adr"]["knobs"][parameter.name]["low"] - parameter.minimum) / span for record in records]
        high = [(record["adr"]["knobs"][parameter.name]["high"] - parameter.minimum) / span for record in records]
        line = axis.plot(iteration, high, label=parameter.name)[0]
        axis.plot(iteration, low, color=line.get_color(), linestyle="--")
    axis.set_title("ADR ranges (0 = knob minimum, 1 = maximum; dashed: low edge)")
    axis.legend(fontsize=7)

    # Runs before the lag slots existed judge the learner against the best policy only.
    judge = "lag" if "lag" in records[-1] else "gate"
    axis = axes[0, 1]
    if judge == "lag":
        axis.plot(iteration, [record["lag"]["window_score"] for record in records], color="tab:green",
                  label="vs itself lagged (rolling)")
    axis.plot(iteration, [record["gate"]["window_score"] for record in records], color="tab:red", alpha=0.6,
              label="vs best policy (rolling)")
    axis.axhline(0.5, color="gray", linestyle=":")
    axis.set_ylabel("learner's match score")
    axis.legend(fontsize=8, loc="lower left")
    twin = axis.twinx()
    twin.plot(iteration, [record["gate"].get("generation", record["gate"].get("opponent")) for record in records],
              color="black")
    twin.set_ylabel("best-policy generation")
    axis.set_title("Progress: match score (0.5 = even) and best-policy generation")

    axis = axes[1, 0]
    for outcome in ("wins", "draws", "losses"):
        share = [
            record[judge][outcome] / record[judge]["matches"] if record[judge]["matches"] else None
            for record in records
        ]
        axis.plot(iteration, smooth(share, args.smooth), label=outcome)
    axis.set_title("Learner's matches against " + ("its lagged self" if judge == "lag" else "the best policy"))
    axis.legend(fontsize=8)

    axis = axes[1, 1]
    series = {
        "self-play: advantaged team scores": ("selfplay", "advantaged_goal"),
        "self-play: advantaged team concedes": ("selfplay", "advantaged_conceded"),
        "probe: red scores vs best": ("probe", "success"),
        "self-play: boundary": ("selfplay", "boundary"),
    }
    for label, (kind, column) in series.items():
        axis.plot(
            iteration, smooth([record["summary"].get(kind, {}).get(column) for record in records], args.smooth), label=label
        )
    axis.set_title("Episode outcomes")
    axis.legend(fontsize=8)

    axis = axes[2, 0]
    for kind in ("selfplay", "match"):
        axis.plot(
            iteration,
            smooth([record["summary"].get(kind, {}).get("seconds") for record in records], args.smooth),
            label=f"{kind} episode s",
        )
    axis.set_ylabel("seconds")
    twin = axis.twinx()
    twin.plot(
        iteration,
        smooth([record["summary"].get("selfplay", {}).get("falls_per_robot") for record in records], args.smooth),
        color="tab:gray",
    )
    twin.set_ylabel("falls per robot-episode (self-play)", color="tab:gray")
    axis.set_title("Episode length and falls")
    axis.legend(fontsize=8)

    axis = axes[2, 1]
    axis.plot(iteration, [record["timing"]["robot_steps_per_second"] for record in records])
    axis.set_title("Robot steps per second")
    for axis in axes[-1]:
        axis.set_xlabel("iteration")
    figure.tight_layout()
    figure.savefig(args.output, dpi=110)


if __name__ == "__main__":
    main()
