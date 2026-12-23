"""Exercise all 18 configurations on scheduled data without loading model weights."""

import json

import torch

from scr.checks.check_external import mock
from scr.evaluation.challenge import train_grid
from scr.inputs.ready import check
from scr.inputs.wording import training_rows
from scr.paths import DATA
from scr.run import HISTORY, METHODS
from scr.task import N
from scr.training.external import mg_return, preference_batches, rloo_samples
from scr.training.policy import MODES, branch_costs, rollout


def main():
    check()
    torch.set_num_threads(1)
    data = training_rows()
    plans = json.loads((DATA / "orders.json").read_bytes())
    assert set(MODES) == set(["eval", "sft", *HISTORY, *METHODS])
    assert len(MODES) == 18
    for seed in (17, 27, 37):
        plan = plans[f"{seed}-70"]
        rows = [data[i] for i in plan["indices"]]
        for bs in (2, 4, 8):
            pos = plan["positions"][: len(rows) // bs]
            assert set(pos) == set(range(N))
        sample = rows[:8]
        for context in (None, *HISTORY):
            _, a = rollout(sample, mock, teacher=True, context=context)
            assert all(
                seq == [e["truth"][t][e["events"][t][0]] for t in range(N)]
                for seq, e in zip(a, sample)
            )
        u = torch.rand(8, N, generator=torch.Generator().manual_seed(seed))
        for mode in METHODS:
            if mode == "dpo":
                cache = preference_batches(
                    rows, 4, seed, mock, rollout, branch_costs, plan["positions"]
                )
                cost = torch.cat([v[-1] for v in cache])
                assert cost.shape == (3360, 3) and torch.isfinite(cost).all()
                informative = (cost.max(1).values - cost.min(1).values > 1e-7).sum().item()
                assert informative > 0
                print("Synthetic policy only, seed", seed, "non-tied", informative)
                continue
            if mode.startswith("grid_"):
                adjusted = train_grid(data, mode)
                batch = [adjusted[i] for i in plan["indices"] if data[i] != adjusted[i]][:8]
                assert len(batch) == 8
            else:
                batch = sample
            _, acts = rollout(batch, mock, u, teacher=mode == "continue")
            t = plan["positions"][0]
            if mode == "mgpo":
                scores = torch.tensor([mg_return(e, a, t) for e, a in zip(batch, acts)])
            elif mode == "rloo":
                _, scores = rloo_samples(batch, acts, t, mock, torch.Generator().manual_seed(seed))
            elif mode in ("return", "terminal"):
                from scr.task import credit

                scores = torch.tensor([credit(e, a, mode) for e, a in zip(batch, acts)])
            elif mode == "continue":
                continue
            else:
                scores = branch_costs(batch, acts, u, t, mock, mode)
            assert torch.isfinite(scores).all()
    print("18 data paths and all default seeds passed")


if __name__ == "__main__":
    main()
