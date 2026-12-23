"""Data audit and no-weight server path smoke tests."""

import hashlib
import json

import torch

from scr.evaluation.metrics import baseline, summary
from scr.paths import checks_dir
from scr.task import TEXT, N, load, prompt, replay, status, update
from scr.training.policy import MODES, branch_costs, objective, rollout


def mock_test(rows):
    calls = 0

    def mock(messages):
        nonlocal calls
        calls += len(messages)
        return torch.tensor(
            [[b / 64 for b in hashlib.sha256(s.encode()).digest()[:3]] for s in messages]
        )

    torch.manual_seed(41)
    u = torch.rand(len(rows), N)
    _, acts = rollout(rows, mock, u)
    gold = rollout(rows, None, teacher=True)[1]
    assert all(replay(e, a)[-1]["exact"] for e, a in zip(rows, gold))
    cost = 0
    for t in range(N):
        calls = 0
        q = branch_costs(rows, acts, u, t, mock, "reroll")
        cost += calls
        # Independent unmerged implementation, recomputing all three suffixes.
        for i, (e, seq) in enumerate(zip(rows, acts)):
            for x in range(3):
                alt = list(seq)
                alt[t] = x
                mem = e["start"]
                for k in range(N):
                    if k > t:
                        p = mock([prompt(e, mem, k)]).softmax(-1)[0]
                        alt[k] = int((p.cumsum(0)[:2] < u[i, k]).sum())
                    mem = update(mem, e["events"][k][0], alt[k])
                expected = sum(r["loss"] for r in replay(e, alt)[t:]) / N
                assert abs(expected - float(q[i, x])) < 1e-6
        for mode in MODES[1:]:
            if mode in ("rloo", "dpo"):
                continue  # Separate estimator tests in check_external.py
            values = torch.randn(len(rows)) if mode in ("return", "terminal", "mgpo") else q
            if mode in ("logical", "local", "immediate", "independent"):
                values = branch_costs(rows, acts, u, t, mock, mode)
            logits = torch.zeros(len(rows), 3, requires_grad=True)
            loss = objective(logits, torch.tensor([a[t] for a in acts]), mode, values)
            assert torch.isfinite(torch.autograd.grad(loss, logits)[0]).all()
    return dict(
        merged_suffix_prompts=cost,
        full_suffix_prompts=len(rows) * 3 * 15,
        reuse_only_prompts=len(rows) * 2 * 15,
    )


def main():
    torch.set_num_threads(1)
    report = {}
    seen, prompts = set(), set()
    for split in TEXT:
        rows = load(split)
        times = {e["t"] // 96 for e in rows}
        assert not seen & times
        seen.update(times)
        assert len(rows) == 48 * len(times)
        texts = set()
        for e in rows:
            mem = e["start"]
            for t, (k, _, _) in enumerate(e["events"]):
                safe = {key: e[key] for key in ("sites", "owners", "ids", "events")}
                safe["events"] = safe["events"][: t + 1]
                s = prompt(e, mem, t)
                assert s == prompt(safe, mem, t)
                texts.add(s)
                mem = e["truth"][t]
            for mask, (power, used) in enumerate(e["table"]):
                assert not (mask & used) and power >= 0
                assert all(
                    power >= p - 1e-7
                    for other, (p, _) in enumerate(e["table"])
                    if (mask & other) == mask
                )
        assert not prompts & texts
        prompts.update(texts)
        for a, b in zip(rows[::2], rows[1::2]):
            if a["focus"]:
                assert a["events"][1:] == b["events"][1:] and a["targets"] == b["targets"]
                assert status(a["truth"][0]) == status(b["truth"][0])
                assert a["truth"][0] != b["truth"][0]
        results = {
            method: summary(
                rows, None if method == "site_only" else [baseline(e, method) for e in rows]
            )
            for method in ("dictionary", "regex", "site_only", "frozen")
        }
        assert results["dictionary"]["all"]["trajectory_exact"] == 1
        assert results["site_only"]["paired_decision_accuracy"] == 0
        report[split] = dict(days=len(times), unique_teacher_prompts=len(texts), results=results)
        print(split, len(times), len(texts), results["regex"]["all"], flush=True)
        if split == "train":
            report["mock"] = mock_test(rows[:32])
    print(report["mock"])
    (checks_dir() / "checks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
