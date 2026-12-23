"""Prior-work baselines adapted to the shared three-action policy. See BASELINES.md."""

import torch
import torch.nn.functional as F

from scr.task import N, evaluate, prompt, replay, update

HISTORY = ("history", "lookup")
PRIOR = ("mgpo", "rloo", "dpo")


def history_prompt(e, t, mode):
    # No predicted memory; rebuild from initial ledger and raw past events only.
    assert mode in HISTORY
    k = e["events"][t][0]
    past = [
        f"{sender}关于{e['ids'][j]}号：{text}"
        for j, sender, text in e["events"][:t]
        if mode == "history" or j == k
    ]
    initial, request = prompt(e, e["start"], t).split("\n新通知 ", 1)
    return (
        "下面的状态是窗口开始时的初始记录。"
        + initial
        + "\n此前通知按时间先后排列：\n"
        + ("\n".join(past) or "无")
        + "\n新通知 "
        + request
    )


def mg_return(e, actions, t):
    """MGPO eq. 9, factual remaining utility minus frozen pre-write utility."""
    m = e["start"]
    for j in range(t):
        m = update(m, e["events"][j][0], actions[j])
    inherited = sum(evaluate(e, j, m)["loss"] for j in range(t, N))
    factual = sum(x["loss"] for x in replay(e, actions)[t:])
    return (inherited - factual) / N


class Calibration:
    def __init__(self):
        self.mean = [0.0] * N
        self.scale2 = 1.0

    def advantage(self, g, t):
        residual = g - self.mean[t]
        adv = residual / (self.scale2 + 1e-8) ** 0.5
        self.mean[t] = 0.95 * self.mean[t] + 0.05 * g.mean().item()
        self.scale2 = 0.95 * self.scale2 + 0.05 * residual.square().mean().item()
        return adv


def leave_one_out(returns):
    k = returns.shape[1]
    assert k >= 2
    return returns - (returns.sum(1, keepdim=True) - returns) / (k - 1)


def rloo_samples(batch, acts, t, infer, rng, k=4):
    # One common observed prefix; independently sample k writes and continuations.
    mem, paths = [], []
    for e, a in zip(batch, acts):
        m = e["start"]
        for j in range(t):
            m = update(m, e["events"][j][0], a[j])
        mem.extend([m] * k)
        paths.extend([a[:t] for _ in range(k)])
    for j in range(t, N):
        probs = infer([prompt(batch[i // k], m, j) for i, m in enumerate(mem)]).softmax(-1)
        u = torch.rand(len(paths), 1, generator=rng)
        choices = (probs.cumsum(1)[:, :2] < u).sum(1).tolist()
        for i, x in enumerate(choices):
            paths[i].append(x)
            mem[i] = update(mem[i], batch[i // k]["events"][j][0], x)
    rewards = torch.tensor(
        [-sum(r["loss"] for r in replay(batch[i // k], a)[t:]) / N for i, a in enumerate(paths)]
    ).reshape(-1, k)
    action = torch.tensor([a[t] for a in paths]).reshape(-1, k)
    return action, leave_one_out(rewards)


def dpo_loss(logits, reference, cost, beta=0.1):
    # All strictly ordered pairs. Average inside each history, excluding indifferent histories.
    delta = logits.log_softmax(1) - reference.detach().log_softmax(1)
    win = cost[:, :, None] + 1e-7 < cost[:, None, :]
    loss = -F.logsigmoid(beta * (delta[:, :, None] - delta[:, None, :]))
    n = win.sum((1, 2))
    per_row = (loss * win).sum((1, 2)) / n.clamp_min(1)
    return per_row.sum() / (n > 0).sum().clamp_min(1)


def preference_batches(rows, bs, seed, infer, rollout, branch_costs, positions):
    """Offline cache. Finish all reference forwards before any update."""
    generator = torch.Generator().manual_seed(seed)
    # Caller supplies write positions shared with the other post-training methods.
    cache = []
    for i in range(0, len(rows), bs):
        batch = rows[i : i + bs]
        t = positions[i // bs]
        u = torch.rand(len(batch), N, generator=generator)
        texts, acts = rollout(batch, infer, u)
        ref = infer([x[t] for x in texts])
        costs = branch_costs(batch, acts, u, t, infer, "reroll")
        cache.append((texts, acts, ref, costs))
    return cache
