"""P2. Deterministic reader, event log and per-write intervention."""

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 6
STATES = ["无约束", "禁放", "待确认"]
TEXT = json.loads((HERE / "notice_bank.json").read_bytes())


def load(split):
    data = (HERE / f"{split}.jsonl").read_bytes()
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest[split]["sha256"]:
        raise ValueError("Data checksum mismatch")
    return [json.loads(line) for line in data.splitlines()]


def prompt(e, mem, t):
    k, sender, text = e["events"][t]
    rows = [
        f"MG{e['sites'][i // 2]} {num}号 签发方{e['owners'][i]} {STATES[v]}"
        for i, (num, v) in enumerate(zip(e["ids"], mem))
    ]
    return (
        "同一服务窗，每单独立。只有原签发方能更改本单。未批准、转抄、越权均沿用原状态。"
        "已撤单但恢复未获许可须待确认。\n"
        + "\n".join(rows)
        + f"\n新通知 {sender}关于{e['ids'][k]}号：{text}。"
        "\n仅回答该单更新后的状态。A无约束 B禁放 C待确认"
    )


def update(mem, k, action):
    out = list(mem)
    out[k] = int(action)
    return out


def status(mem):
    return int(any(mem[:2])) + 2 * int(any(mem[2:]))


def evaluate(e, t, mem):
    truth = e["truth"][t]
    pred, real = status(mem), status(truth)
    power, used = e["table"][pred]
    actual = e["table"][real][0]
    target = e["targets"][t]
    yes, possible = power >= target, actual >= target
    fp, fn = int(yes and not possible), int(not yes and possible)
    bad = int(yes and bool(used & real))
    err = abs(power - actual)
    return dict(
        fp=fp,
        fn=fn,
        bad=bad,
        feasible=int(possible),
        exact=int(mem == truth),
        mae=err,
        loss=2 * fp + fn + bad + 0.1 * err,
    )


def replay(e, actions):
    mem = e["start"]
    trace = []
    for t, a in enumerate(actions):
        mem = update(mem, e["events"][t][0], a)
        trace.append(evaluate(e, t, mem))
    return trace


def credit(e, actions, mode):
    """Scores used by the sampled terminal and reward-to-go baselines."""
    losses = [r["loss"] for r in replay(e, actions)]
    if mode == "terminal":
        return [-losses[-1]] * N
    if mode == "return":
        return [-sum(losses[t:]) / N for t in range(N)]
    raise ValueError(mode)


def rule(e, mem, t, full=False):
    k, sender, text = e["events"][t]
    if sender != e["owners"][k]:
        return mem[k]
    for split in TEXT if full else ["train"]:
        for action, phrases in enumerate(TEXT[split]):
            if text in phrases:
                return mem[k] if action == 3 else action
    if re.search("存档|讨论|未被|未获批准|草案|仅供|不予", text):
        return mem[k]
    if re.search("待|还需|尚未|还在|等书面|未签|未批|未回", text):
        return 2
    if re.search("不得|退出|停止|禁止|禁放|停用|暂停执行", text):
        return 1
    if re.search("准|同意|恢复|复运", text):
        return 0
    return mem[k]
