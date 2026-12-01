"""Accuracy per condition from a results.jsonl, compared with the baseline item by item."""

import argparse
import json
from collections import defaultdict
from statistics import mean


def summarize(rows):
    """One summary per (condition, width, depth, carry).

    Accuracy is computed per tree (seed) or per baseline repeat, then reported as the mean and
    range across them. Wins and losses compare every answer with baseline repeat 0 on the same item.
    """
    baseline = {r["item"]: r["answer"] == r["label"] for r in rows
                if r["condition"] == "baseline" and r["repeat"] == 0 and not r["error"]}
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"], r["width"], r["depth"], r["carry"]].append(r)

    summaries = []
    for (condition, width, depth, carry), group in groups.items():
        ok = [r for r in group if not r["error"]]
        runs = defaultdict(list)  # seed or repeat -> correctness per item
        for r in ok:
            runs[r["seed"] if r["seed"] is not None else r["repeat"]].append(r["answer"] == r["label"])
        accuracies = [mean(v) for v in runs.values()]
        wins = sum(r["answer"] == r["label"] and not baseline.get(r["item"], True) for r in ok)
        losses = sum(r["answer"] != r["label"] and baseline.get(r["item"], False) for r in ok)
        summaries.append({
            "condition": condition, "width": width, "depth": depth, "carry": carry,
            "accuracy": mean(accuracies) if accuracies else None,
            "min": min(accuracies, default=None), "max": max(accuracies, default=None),
            "runs": len(runs), "items": len({r["item"] for r in ok}),
            "calls": mean(calls) if (calls := [r["calls"] for r in ok if r["calls"] is not None]) else None,
            "wins": wins, "losses": losses, "errors": len(group) - len(ok),
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(prog="sowr-report", description=__doc__)
    parser.add_argument("results", help="a results.jsonl written by sowr")
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.results) if line.strip()]

    def show(v, pct=False):
        return "-" if v is None else f"{v:.0%}" if pct else str(v)

    header = ["condition", "width", "depth", "carry", "accuracy", "range", "runs", "items", "calls", "+/- vs baseline", "errors"]
    lines = [[s["condition"], show(s["width"]), show(s["depth"]), show(s["carry"]), show(s["accuracy"], True),
              f"{show(s['min'], True)}–{show(s['max'], True)}", str(s["runs"]), str(s["items"]),
              "-" if s["calls"] is None else f"{s['calls']:.1f}", f"+{s['wins']}/-{s['losses']}", str(s["errors"])]
             for s in sorted(summarize(rows), key=lambda s: -(s["accuracy"] or 0))]
    widths = [max(len(x) for x in col) for col in zip(header, *lines)]
    for line in [header, *lines]:
        print("  ".join(x.ljust(w) for x, w in zip(line, widths)))
