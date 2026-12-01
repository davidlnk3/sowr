"""Accuracy per condition from a results.jsonl, compared with the baseline item by item."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def average(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return mean(values) if values else None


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
            "calls": average(ok, "calls"), "seconds": average(ok, "seconds"),
            "generator_usd": average(ok, "generator_usd"), "decider_tokens": average(ok, "decider_tokens"),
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

    def per_item(v, fmt):
        return "-" if v is None else format(v, fmt)

    header = ["condition", "width", "depth", "carry", "accuracy", "range", "runs", "items", "calls", "seconds",
              "generator $", "decider tokens", "+/- vs baseline", "errors"]
    lines = [[s["condition"], show(s["width"]), show(s["depth"]), show(s["carry"]), show(s["accuracy"], True),
              f"{show(s['min'], True)}–{show(s['max'], True)}", str(s["runs"]), str(s["items"]),
              per_item(s["calls"], ".1f"), per_item(s["seconds"], ".2f"), per_item(s["generator_usd"], ".6f"),
              per_item(s["decider_tokens"], ".0f"), f"+{s['wins']}/-{s['losses']}", str(s["errors"])]
             for s in sorted(summarize(rows), key=lambda s: -(s["accuracy"] or 0))]
    widths = [max(len(x) for x in col) for col in zip(header, *lines)]
    for line in [header, *lines]:
        print("  ".join(x.ljust(w) for x, w in zip(line, widths)))
    print("\nseconds, generator $ and decider tokens are per item")

    builds = Path(args.results).parent / "trees" / "builds.jsonl"
    if builds.exists():
        rows = [json.loads(line) for line in open(builds) if line.strip()]
        print(f"One-time writing of {len(rows)} trees and rewritten roots: "
              f"${sum(r['generator_usd'] for r in rows):.6f}, {sum(r['seconds'] for r in rows):.0f} s")
