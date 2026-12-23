"""Frozen, paired, evaluation-only text and grid interventions."""

import csv
import hashlib
import json
import math
from collections import Counter

from scr.evaluation.metrics import baseline, summary
from scr.paths import DATA
from scr.task import TEXT, load, prompt, rule, status, update


def digest(name):
    return hashlib.sha256((DATA / name).read_bytes()).hexdigest()


def single_steps(infer=None):
    """Cross each sentence with the same six authority/prior-state conditions."""
    lines = (DATA / "holdout.tsv").read_text(encoding="utf8").splitlines()[1:]
    rows, expected, tags, guesses = [], [], [], []
    base = load("test")[0]
    for family, *phrases in csv.reader(lines, delimiter="\t"):
        for op, text in enumerate(phrases):
            for wrong in (0, 1):
                for old in range(3):
                    e = dict(base, events=[[0, base["owners"][wrong], text]])
                    mem = [old, 0, 1, 2]
                    rows.append(prompt(e, mem, 0))
                    expected.append(old if wrong or op == 3 else op)
                    tags.append((family, wrong))
                    guesses.append(rule(e, mem, 0))
    if infer is not None:
        guesses = infer(rows).argmax(-1).tolist()
    assert len(rows) == len(set(rows)) == len(guesses) == 576
    good = [int(x == y) for x, y in zip(expected, guesses)]
    return dict(
        total=len(rows),
        accuracy=sum(good) / len(rows),
        authorized=sum(good[i] for i, (_, w) in enumerate(tags) if not w) / 288,
        unauthorized=sum(good[i] for i, (_, w) in enumerate(tags) if w) / 288,
        families={
            name: sum(good[i] for i, (n, _) in enumerate(tags) if n == name) / 24
            for name in sorted({n for n, _ in tags})
        },
    )


def paired_language(rows):
    lines = (DATA / "holdout.tsv").read_text(encoding="utf8").splitlines()
    items = list(csv.reader(lines, delimiter="\t"))[1:]
    assert all(len(r) == 5 for r in items) and len(items) == 24
    mapping = {x: i for family in TEXT.values() for i, terms in enumerate(family) for x in terms}
    entries = {s: i for row in items for i, s in enumerate(row[1:])}
    assert len(entries) == 96 and not entries.keys() & mapping.keys()
    new = []
    counts = Counter()
    for idx, e in enumerate(rows):
        mem = e["start"]
        events = []
        for t, (k, owner, text) in enumerate(e["events"]):
            # Retain identical suffix notices within each critical pair.
            key = (e["pair"] if e["focus"] else str(idx)) + "-" + str(t)
            j = int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(items)
            phrase = items[j][1 + mapping[text]]
            counts[phrase] += 1
            events.append([k, owner, phrase])
            op = entries[phrase]
            if owner == e["owners"][k] and op != 3:
                mem = update(mem, k, op)
            assert mem == e["truth"][t]
        new.append(dict(e, events=events))
    assert len(counts) == 96
    for a, b in zip(new[::2], new[1::2]):
        if a["focus"]:
            assert a["events"][1:] == b["events"][1:]
    return new


def grid_rows(rows, split):
    data = json.loads((DATA / "grid.json").read_bytes())[split]
    assert set(data["days"]) == {str(e["t"]) for e in rows}
    return {
        key: [dict(e, table=alt[key]) for e, alt in zip(rows, data["options"], strict=True)]
        for key in ("filtered", "unfiltered")
    }


def train_grid(rows, mode):
    data = json.loads((DATA / "train_grid.json").read_bytes())
    assert data["source"] == digest("train.jsonl")
    days = set(map(int, data["days"]))
    assert len(days) == 20 and all(t // 96 < 244 for t in days)
    assert len(rows) == 3360 and len(data["options"]) == 960
    assert sum(e["t"] in days for e in rows) == 960
    key = {"grid_raw": "unfiltered", "grid_safe": "filtered"}[mode]
    tables = iter(data["options"])
    return [dict(e, table=next(tables)[key]) if e["t"] in days else e for e in rows]


def grid_counts(rows, grids):
    counts = Counter()
    witness = None
    for e, f, u in zip(rows, grids["filtered"], grids["unfiltered"], strict=True):
        for t, mem in enumerate(e["truth"]):
            mask = status(mem)
            target = e["targets"][t]
            normal, filtered, unfiltered = [x["table"][mask][0] for x in (e, f, u)]
            assert filtered <= unfiltered + 1e-8
            counts["steps"] += 1
            counts["voltage_change"] += int((normal >= target) != (filtered >= target))
            counts["capacity_reduced"] += int(unfiltered > filtered + 1e-6)
            if unfiltered >= target > filtered:
                counts["unsafe_accept"] += 1
                counts["critical" if e["focus"] else "random"] += 1
                if not e["focus"] and witness is None:
                    witness = dict(
                        pair=e["pair"],
                        ids=e["ids"],
                        step=t + 1,
                        requested=target,
                        unfiltered=unfiltered,
                        filtered=filtered,
                        normal=normal,
                        mask=mask,
                    )
    return dict(counts=counts, witness=witness)


def score_grid(rows, split, pred):
    grids = grid_rows(rows, split)
    return summary(grids["filtered"], pred)


def analyze():
    report = {}
    report["single"] = single_steps()
    for s in ("val", "test"):
        rows = load(s)
        grids = grid_rows(rows, s)
        counts = grid_counts(rows, grids)
        report[s] = counts
        print(s, counts)
    rows = load("test")
    alt = paired_language(rows)
    report["hashes"] = {
        p: digest(p) for p in ("grid.json", "holdout.tsv", "test.jsonl", "val.jsonl")
    }
    for key, items in (("original", rows), ("language", alt)):
        pred = [baseline(e, "regex") for e in items]
        report[key] = dict(normal=summary(items, pred), grid=score_grid(items, "test", pred))
        print(key, report[key]["normal"]["all"])
    return report


def check_frozen_result(result):
    """Allow only floating-point summation noise across Python versions."""
    expected = json.loads((DATA / "challenge.json").read_bytes())

    def compare(actual, reference, path):
        if type(actual) is type(reference):
            if isinstance(reference, dict) and actual.keys() == reference.keys():
                for key in reference:
                    compare(actual[key], reference[key], f"{path}.{key}")
                return
            if isinstance(reference, list) and len(actual) == len(reference):
                for i, value in enumerate(reference):
                    compare(actual[i], value, f"{path}[{i}]")
                return
            if isinstance(reference, float) and math.isclose(
                actual, reference, rel_tol=0.0, abs_tol=1e-12
            ):
                return
            if actual == reference:
                return
        raise AssertionError(f"Frozen evaluation differs at {path}")

    compare(json.loads(json.dumps(result)), expected, "challenge")


def validate(split="test"):
    expected = json.loads((DATA / "challenge.json").read_bytes())["hashes"]
    if split == "val":
        expected = {k: expected[k] for k in ("grid.json", "val.jsonl")}
    if any(digest(name) != v for name, v in expected.items()):
        raise ValueError("Frozen evaluation inputs changed")


if __name__ == "__main__":
    result = analyze()
    output = DATA / "challenge.json"
    if output.exists():
        validate()
        check_frozen_result(result)
    else:
        output.write_text(json.dumps(result, indent=2))
