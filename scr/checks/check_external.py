"""No-weight regressions for external baselines; no optimizer steps."""

import hashlib
import random
import subprocess
import sys
import tempfile

import torch

from scr.paths import checks_dir
from scr.task import N, evaluate, load, update
from scr.training.external import (
    HISTORY,
    Calibration,
    dpo_loss,
    history_prompt,
    leave_one_out,
    mg_return,
    preference_batches,
    rloo_samples,
)
from scr.training.policy import branch_costs, rollout


def mock(messages):
    return torch.tensor(
        [[v / 128 for v in hashlib.sha256(s.encode()).digest()[:3]] for s in messages]
    )


def main():
    torch.set_num_threads(1)
    rows = load("train")[:48]
    rng = random.Random(903)
    # Verify Eq.9 against explicit Eq.5 double sums, including every suffix.
    for e in rows:
        acts = [rng.randrange(3) for _ in range(N)]
        states = [e["start"]]
        for t, a in enumerate(acts):
            states.append(update(states[-1], e["events"][t][0], a))
            for mode in HISTORY:
                clean = {k: e[k] for k in ("sites", "ids", "owners", "start")}
                clean["events"] = e["events"][: t + 1]
                assert history_prompt(e, t, mode) == history_prompt(clean, t, mode)
        for t in range(N):
            gains = (
                sum(
                    evaluate(e, j, states[k])["loss"] - evaluate(e, j, states[k + 1])["loss"]
                    for k in range(t, N)
                    for j in range(k, N)
                )
                / N
            )
            assert abs(mg_return(e, acts, t) - gains) < 1e-8
    for mode in HISTORY:
        texts, actions = rollout(rows, mock, context=mode)
        assert all(len(a) == N for a in actions)
        assert all(
            texts[i][t] == history_prompt(e, t, mode) for i, e in enumerate(rows) for t in range(N)
        )
    cal = Calibration()
    assert torch.isfinite(cal.advantage(torch.zeros(4), 2)).all()
    r = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    torch.testing.assert_close(leave_one_out(r), torch.tensor([[-2.0, -2 / 3, 2 / 3, 2.0]]))
    positions = list(range(N)) * 2
    cache = preference_batches(rows, 4, 17, mock, rollout, branch_costs, positions)
    gen = torch.Generator().manual_seed(222)
    for i, (_, acts, ref, costs) in enumerate(cache):
        a, adv = rloo_samples(rows[4 * i : 4 * i + 4], acts, positions[i], mock, gen)
        assert a.shape == (4, 4) and torch.max(adv.sum(1).abs()) < 1e-5
        assert torch.isfinite(dpo_loss(ref, ref, costs))
    logits = torch.zeros(1, 3, requires_grad=True)
    identical = torch.zeros_like(logits)
    loss = dpo_loss(logits, identical, torch.tensor([[0.0, 1.0, 1.0]]))
    g = torch.autograd.grad(loss, logits)[0]
    assert g[0, 0] < 0 and g[0, 1] == g[0, 2] > 0
    assert dpo_loss(logits, identical, identical).item() == 0
    with tempfile.TemporaryDirectory(dir=checks_dir()) as tmp:
        for stage, expected in [
            ("compare", "training 7 evaluation only 1"),
            ("test", "training 0 evaluation only 8"),
        ]:
            result = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "scr.run",
                    stage,
                    "mock",
                    "--plan",
                    "--root",
                    tmp,
                    "--literature",
                ],
                text=True,
            )
            assert result.strip() == expected
    print(
        "PASS: 288 MGPO return identities, prefix isolation, history and lookup prompts, RLOO groups, DPO preference directions and ties, 8-arm schedule"
    )


if __name__ == "__main__":
    main()
