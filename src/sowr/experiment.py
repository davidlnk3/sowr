"""Run the baselines and the width x depth grid over a dataset.

A dataset is a directory with:
- root.json: the hand-written root decision, as a Decider question
- items.jsonl: the evaluation items, one {"id", "state", "label"} per line, where state is a dict
- validation.jsonl: held-out items in the same format; their inputs are the Generator's examples
"""

import json
import time
from pathlib import Path

from . import decision, llm
from .decision import DECIDER, answer_questions
from .tree import answer_tree, considerations, truncate

N_EXAMPLES = 3


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_dataset(path):
    path = Path(path)
    root = json.loads((path / "root.json").read_text())
    return path.name, root, read_jsonl(path / "items.jsonl"), read_jsonl(path / "validation.jsonl")


def measured(work):
    """Run work() and return its result with how long it took and what it cost."""
    start, usd, tokens = time.perf_counter(), llm.SPENT["usd"], decision.SPENT["tokens"]
    result = work()
    return result, {"seconds": round(time.perf_counter() - start, 3),
                    "generator_usd": llm.SPENT["usd"] - usd, "decider_tokens": decision.SPENT["tokens"] - tokens}


def load_or_write(path, write):
    """Each tree or rewritten root is written once and then reused for every input, condition and rerun.

    What writing it cost is appended to trees/builds.jsonl.
    """
    if path.exists():
        return json.loads(path.read_text())
    written, cost = measured(write)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(written, ensure_ascii=False, indent=2))
    with open(path.parents[2] / "builds.jsonl", "a") as builds:
        builds.write(json.dumps({"file": path.relative_to(path.parents[2]).as_posix(), **cost}) + "\n")
    return written


def load_or_fail(path, write):
    try:
        return load_or_write(path, write)
    except Exception as e:
        return e


def run(dataset_dir, generator_name, widths, max_depth, limit, out_dir,
        baseline_repeats=1, seeds=(0, 1, 2), decider=DECIDER, decide=None, chat=llm.chat):
    decide = decide or (lambda questions, state: answer_questions(questions, state, decider))
    name, root, items, validation = load_dataset(dataset_dir)
    examples = [v["state"] for v in validation[:N_EXAMPLES]]
    generator = llm.GENERATORS[generator_name]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = out_dir / "trees" / name / generator_name
    # each value is the tree or rewritten root, or the exception that stopped it
    trees = {(width, seed): load_or_fail(saved / f"w{width}-s{seed}.json", lambda: llm.build_tree(
                 generator, examples, root, width, max_depth, seed, chat))
             for width in widths for seed in seeds}
    rewritten = {seed: load_or_fail(saved / f"root-s{seed}.json", lambda: llm.rewrite_root(
                     generator, examples, root, seed, chat))
                 for seed in seeds}

    conditions = [c for d in range(1, max_depth + 1) for c in (("tree", d, "children"), ("context_only", d, None))]
    conditions += [("tree", max_depth, "subtree")] * (max_depth >= 2)

    with open(out_dir / "results.jsonl", "a") as results:
        for item in items[:limit]:
            state = item["state"]

            def record(condition, width=None, seed=None, depth=None, carry=None, repeat=None,
                       answer=None, calls=None, error=None, cost=None):
                row = {
                    "dataset": name, "item": item["id"], "label": item["label"], "condition": condition,
                    "decider": decider, "generator": generator_name, "width": width, "seed": seed,
                    "depth": depth, "carry": carry, "repeat": repeat, "answer": answer and answer.get("answer"),
                    "confidence": answer and answer.get("confidence"), "calls": calls, "error": error,
                    **(cost or {"seconds": None, "generator_usd": None, "decider_tokens": None}),
                }
                results.write(json.dumps(row, ensure_ascii=False) + "\n")
                results.flush()

            for r in range(baseline_repeats):
                try:
                    (answers, calls), cost = measured(lambda: answer_tree(
                        {"id": "r", "question": root, "children": []}, state, decide))
                    record("baseline", depth=0, repeat=r, answer=answers["r"], calls=calls, cost=cost)
                except Exception as e:
                    record("baseline", depth=0, repeat=r, error=repr(e))

            try:
                answer, cost = measured(lambda: llm.answer_directly(generator, state, root, chat))
                record("generator_only", answer=answer, cost=cost)
            except Exception as e:
                record("generator_only", error=repr(e))

            for seed, question in rewritten.items():
                try:
                    if isinstance(question, Exception):
                        raise question
                    answers, cost = measured(lambda: decide({"r": question}, state))
                    record("rewritten_root", seed=seed, depth=0, answer=answers["r"], calls=1, cost=cost)
                except Exception as e:
                    record("rewritten_root", seed=seed, depth=0, error=repr(e))

            for (width, seed), tree in trees.items():
                for condition, depth, carry in conditions:
                    if isinstance(tree, Exception):
                        record(condition, width, seed, depth, carry, error=repr(tree))
                        continue
                    shallow = truncate(tree, depth)
                    try:
                        if condition == "context_only":
                            answers, cost = measured(lambda: decide(
                                {"r": root}, {**state, "considerations": considerations(shallow)}))
                            record(condition, width, seed, depth, answer=answers["r"], calls=1, cost=cost)
                        else:
                            (answers, calls), cost = measured(lambda: answer_tree(shallow, state, decide, carry))
                            record(condition, width, seed, depth, carry, answer=answers["r"], calls=calls, cost=cost)
                    except Exception as e:
                        record(condition, width, seed, depth, carry, error=repr(e))
