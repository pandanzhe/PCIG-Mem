"""Freeze input hashes, exact subset/order indices and held-out rewritten trajectories."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter

from scr.evaluation.challenge import paired_language, train_grid, validate
from scr.paths import DATA
from scr.task import TEXT, N, load, prompt, update

SOURCES = [
    "manifest.json",
    "train.jsonl",
    "val.jsonl",
    "test.jsonl",
    "train_grid.json",
    "grid.json",
    "challenge.json",
    "holdout.tsv",
    "blind_review.csv",
    "stress.json",
]
INDEX = DATA / "ready.json"


def sha(file):
    return hashlib.sha256((DATA / file).read_bytes()).hexdigest()


def check():
    info = json.loads(INDEX.read_bytes())
    for name, digest in info["sha256"].items():
        if sha(name) != digest:
            raise ValueError("Input changed: " + name)
    return info


def schedule(rows, days, seed):
    order = sorted({e["t"] for e in rows})
    random.Random(851).shuffle(order)
    indices = [i for i, e in enumerate(rows) if e["t"] in order[:days]]
    rng = random.Random(seed)
    rng.shuffle(indices)
    positions = [rng.randrange(N) for _ in range(len(indices) // 2)]
    return dict(indices=indices, positions=positions)


def inspect(write=False):
    validate()
    seen, dates = set(), set()
    stats = {}
    for s in TEXT:
        labels, phrases, cases = {}, Counter(), Counter()
        decoder = {text: i for i, items in enumerate(TEXT[s]) for text in items}
        rows = load(s)
        days = Counter(e["t"] // 96 for e in rows)
        assert set(days.values()) == {48} and not dates.intersection(days)
        dates.update(days)
        for e in rows:
            assert len(set(e["ids"])) == len(set(e["owners"])) == 4
            assert len(e["truth"]) == len(e["events"]) == len(e["targets"]) == N
            assert len(e["table"]) == 4 and all(math.isfinite(x) and x > 0 for x in e["targets"])
            mem = e["start"]
            for t, (k, sender, text) in enumerate(e["events"]):
                op = decoder[text]
                a = op if sender == e["owners"][k] and op != 3 else mem[k]
                msg = prompt(e, mem, t)
                assert labels.setdefault(msg, a) == a
                mem = update(mem, k, a)
                assert mem == e["truth"][t]
                cases[a] += 1
                phrases[text] += 1
        assert not seen.intersection(labels) and set(phrases) == set(decoder)
        seen.update(labels)
        stats[s] = dict(
            days=len(days),
            rows=len(rows),
            labels=dict(cases),
            phrases=len(phrases),
            unique_prompts=len(labels),
        )
    train = load("train")
    plans = {}
    for seed in (17, 27, 37):
        prev = set()
        for days in (10, 30, 70):
            plan = schedule(train, days, seed)
            indices = set(plan["indices"])
            assert prev < indices and len(indices) == 48 * days
            prev = indices
            plans[f"{seed}-{days}"] = plan
    for mode in ("grid_safe", "grid_raw"):
        altered = train_grid(train, mode)
        assert all(dict(e, table=x["table"]) == x for e, x in zip(altered, train, strict=True))
    artifacts = {
        "orders.json": json.dumps(plans, separators=(",", ":")).encode(),
        "language.jsonl": "".join(
            json.dumps(e, ensure_ascii=False) + "\n" for e in paired_language(load("test"))
        ).encode(),
    }
    for name, data in artifacts.items():
        if write:
            (DATA / name).write_bytes(data)
        assert (DATA / name).read_bytes() == data
    result = dict(stats=stats, sha256={name: sha(name) for name in SOURCES + list(artifacts)})
    if write:
        INDEX.write_bytes(json.dumps(result, indent=2).encode())
    assert json.loads(json.dumps(result)) == check()
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if not args.freeze:
        check()
    inspect(args.freeze)
