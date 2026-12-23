"""P2.3 train-only language intervention. The P2.2 corpus stays immutable."""

import csv
import json
import random
import re
import sys
import unicodedata
from collections import Counter

from scr.inputs.ready import check, sha
from scr.paths import DATA
from scr.task import TEXT, load, prompt, update

FILE = "train_expanded.jsonl"
BANK = "training_phrases.tsv"
META = DATA / "wording.json"


def training_rows(original=False):
    if original:
        return load("train")
    meta = json.loads(META.read_bytes())
    if any(sha(k) != v for k, v in meta["hashes"].items()):
        raise ValueError("P2.3 data changed")
    return [json.loads(line) for line in (DATA / FILE).read_bytes().splitlines()]


def norm(x):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", x))


def phrases(name):
    lines = (DATA / name).read_text(encoding="utf8").splitlines()
    return list(csv.reader(lines, delimiter="\t"))[1:]


def main(freeze):
    check()
    source = load("train")
    bank = phrases(BANK)
    assert len({r[0] for r in bank}) == len(bank) == 32
    assert all(len(r) == 5 for r in bank)
    pools = [list(group) + [r[i + 1] for r in bank] for i, group in enumerate(TEXT["train"])]
    decoder = {text: i for i, group in enumerate(pools) for text in group}
    clean = {norm(x) for x in decoder}
    assert len(clean) == 136 and "" not in clean
    blocked = [x for split in ("val", "test") for group in TEXT[split] for x in group]
    blocked.extend(x for row in phrases("holdout.tsv") for x in row[1:])
    assert clean.isdisjoint(map(norm, blocked))
    rng = random.Random(97731)
    # Balance by semantic operation. Sample once for each shared continuation.
    pending = [[] for _ in pools]
    shared = {}
    counts, authority, labels = Counter(), Counter(), Counter()
    seen = {}
    rows = []
    for i, e in enumerate(source):
        mem = e["start"]
        events = []
        for t, (k, sender, old) in enumerate(e["events"]):
            op = decoder[old]
            key = (e["pair"] if t and e["focus"] else i, t)
            if key not in shared:
                if not pending[op]:
                    pending[op] = pools[op].copy()
                    rng.shuffle(pending[op])
                shared[key] = pending[op].pop()
            text = shared[key]
            assert decoder[text] == op
            counts[text] += 1
            auth = sender == e["owners"][k]
            authority[text, auth] += 1
            events.append([k, sender, text])
            action = mem[k] if not auth or op == 3 else op
            msg = prompt(dict(e, events=events), mem, t)
            assert seen.setdefault(msg, action) == action
            labels[action] += 1
            mem = update(mem, k, action)
            assert mem == e["truth"][t]
        alt = dict(e, events=events)
        assert dict(alt, events=e["events"]) == e
        assert [v[:2] for v in events] == [v[:2] for v in e["events"]]
        if i % 2 and e["focus"]:
            assert events[1:] == rows[-1]["events"][1:]
        rows.append(alt)
    assert set(counts) == set(decoder)
    assert all(authority[text, True] and authority[text, False] for text in decoder)
    plans = json.loads((DATA / "orders.json").read_bytes())
    coverage = {
        key: len({ev[2] for i in plan["indices"] for ev in rows[i]["events"]})
        for key, plan in plans.items()
    }
    assert min(coverage.values()) == 136
    raw = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows).encode()
    if freeze:
        (DATA / FILE).write_bytes(raw)
    assert (DATA / FILE).read_bytes() == raw
    stats = dict(
        phrases=len(counts),
        min_occurrences=min(counts.values()),
        max_occurrences=max(counts.values()),
        labels=labels,
        unique_prompts=len(seen),
        subset_coverage=coverage,
        normalized_overlap=0,
        hashes={k: sha(k) for k in [BANK, FILE, "ready.json", "train.jsonl", "orders.json"]},
    )
    if freeze:
        META.write_bytes(json.dumps(stats, indent=2).encode())
    assert json.loads(META.read_bytes()) == json.loads(json.dumps(stats))
    assert training_rows() == rows
    print(stats)


if __name__ == "__main__":
    main(sys.argv[1:] == ["--freeze"])
