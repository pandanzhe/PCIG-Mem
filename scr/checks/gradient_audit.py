"""CPU mathematical audit, no training. Enumerate all 3^6 paths under a
memory-dependent toy policy and compare exact gradients with two estimators."""

import json
from itertools import product

import torch

from scr.paths import checks_dir
from scr.task import N, load, replay, update


def audit(e):
    paths = list(product(range(3), repeat=N))
    indices = []
    for path in paths:
        mem = e["start"]
        ix = []
        for t, a in enumerate(path):
            k = e["events"][t][0]
            # State feature couples the two orders at each station.
            ix.append(3 * t + mem[k ^ 1])
            mem = update(mem, k, a)
        indices.append(ix)
    ix = torch.tensor(indices)
    a = torch.tensor(paths)
    losses = torch.tensor(
        [[r["loss"] / N for r in replay(e, path)] for path in paths], dtype=torch.float64
    )
    logits = torch.tensor(
        [[2.0, 0.0, -1.0], [-1.0, 2.0, 0.0], [0.0, -1.0, 2.0]] * N,
        dtype=torch.float64,
        requires_grad=True,
    )
    p = logits.softmax(-1)[ix]
    likelihood = p.gather(-1, a.unsqueeze(-1)).squeeze(-1)
    prob = likelihood.prod(1)
    assert abs(prob.sum().item() - 1) < 1e-10
    exact = torch.autograd.grad((prob * losses.sum(1)).sum(), logits, retain_graph=True)[0]
    full = fixed = sampled = 0.0
    for t in range(N):
        tail = losses[:, t:].sum(1)
        sampled = sampled + (prob.detach() * likelihood[:, t].log() * tail).sum()
        # Sum over continuation actions conditional on this prefix and candidate.
        q = (tail * likelihood[:, t + 1 :].prod(1).detach()).reshape(3**t, 3, -1).sum(2)
        policy = p[:, t]
        q = q.repeat_interleave(3 ** (N - t), dim=0)
        full = full + (prob.detach() * (q * policy).sum(1)).sum()
        # Hold future writes fixed instead. Their distribution depends on old memory.
        frozen = tail.reshape(3**t, 3, -1).transpose(1, 2)
        frozen = frozen[:, None].expand(-1, 3, -1, -1).reshape(-1, 3)
        fixed = fixed + (prob.detach() * (frozen * policy).sum(1)).sum()

    def grad(loss):
        return torch.autograd.grad(loss, logits, retain_graph=True)[0]

    g, h, j = map(grad, (full, fixed, sampled))
    torch.testing.assert_close(exact, g, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(exact, j, rtol=1e-9, atol=1e-10)
    return dict(
        norm=float(exact.norm()),
        recompute_error=float((exact - g).norm()),
        return_error=float((exact - j).norm()),
        fixed_error=float((exact - h).norm()),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = [audit(e) for e in load("train")[:48]]
    report = dict(
        paths_per_trajectory=3**N,
        trajectories=len(results),
        max_recompute_error=max(r["recompute_error"] for r in results),
        max_return_error=max(r["return_error"] for r in results),
        fixed_differs=sum(r["fixed_error"] > 1e-8 for r in results),
        max_fixed_error=max(r["fixed_error"] for r in results),
    )
    print(report)
    (checks_dir() / "gradient.json").write_text(json.dumps(report, indent=2))
