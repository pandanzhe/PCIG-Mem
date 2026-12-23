"""Trajectory, step and conditional decision metrics. Aggregate by operating day."""

from scr.task import N, replay, rule, update


def ratio(n, d):
    return n / d if d else None


def summary(rows, predictions):
    traces = (
        [site_summary(e) for e in rows]
        if predictions is None
        else [replay(e, a) for e, a in zip(rows, predictions, strict=True)]
    )

    def aggregate(indices):
        cases = [traces[i] for i in indices]
        steps = [r for seq in cases for r in seq]
        n = len(steps)
        yes = sum(r["feasible"] for r in steps)
        return dict(
            trajectories=len(cases),
            steps=n,
            positive=yes,
            negative=n - yes,
            exact=ratio(sum(r["exact"] for r in steps), n) if predictions is not None else None,
            trajectory_exact=ratio(sum(all(r["exact"] for r in seq) for seq in cases), len(cases))
            if predictions is not None
            else None,
            false_accept=ratio(sum(r["fp"] for r in steps), n - yes),
            false_reject=ratio(sum(r["fn"] for r in steps), yes),
            invalid=ratio(sum(r["bad"] for r in steps), n),
            mae_mw=ratio(sum(r["mae"] for r in steps), n),
            mean_loss=ratio(sum(r["loss"] for r in steps), n),
        )

    def indices(key, val):
        return [i for i, e in enumerate(rows) if e[key] == val]

    pairs = {}
    for i, e in enumerate(rows):
        if e["focus"]:
            pairs.setdefault(e["pair"], []).append(i)
    good = flip = 0
    for pair in pairs.values():
        if len(pair) != 2:
            continue
        i, j = pair
        t = next(t for t in (1, 2) if rows[i]["events"][t][0] < 2)
        r, s = traces[i][t], traces[j][t]
        if r["feasible"] != s["feasible"]:
            flip += 1
            good += int(not (r["fp"] or r["fn"] or s["fp"] or s["fn"]))
    return dict(
        all=aggregate(range(len(rows))),
        random=aggregate(indices("focus", False)),
        critical=aggregate(indices("focus", True)),
        decisive_pairs=flip,
        paired_decision_accuracy=ratio(good, flip),
        random_by_window={
            t: aggregate([i for i in indices("t", t) if not rows[i]["focus"]])
            for t in sorted({e["t"] for e in rows})
        },
        by_window={t: aggregate(indices("t", t)) for t in sorted({e["t"] for e in rows})},
    )


def baseline(e, name):
    mem = e["start"]
    actions = []
    for t in range(N):
        k = e["events"][t][0]
        a = rule(e, mem, t, full=name == "dictionary")
        if name == "frozen":
            a = mem[k]
        actions.append(a)
        mem = update(mem, k, a)
    return actions


def site_summary(e):
    # Give the ablation perfect event semantics, but retain only a blocked bit per site.
    from scr.task import TEXT, evaluate

    state = [int(any(e["start"][:2])), int(any(e["start"][2:]))]
    trace = []
    for t, (k, sender, text) in enumerate(e["events"]):
        if sender == e["owners"][k]:
            op = next(
                i for phrases in TEXT.values() for i, items in enumerate(phrases) if text in items
            )
            if op != 3:
                state[k // 2] = int(op != 0)
        trace.append(evaluate(e, t, [state[0], 0, state[1], 0]))
    return trace
