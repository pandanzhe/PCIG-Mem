"""Single GPU P2 runner. All three branches see common exogenous events."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from scr.evaluation.challenge import score_grid, single_steps, train_grid, validate
from scr.evaluation.metrics import summary
from scr.inputs.ready import check, schedule
from scr.inputs.wording import training_rows
from scr.paths import DATA
from scr.run import revision
from scr.runtime.action_scoring import action_logits
from scr.runtime.model_runtime import check_adapter, identify, memory, tokenizer
from scr.task import N, credit, load, prompt, replay, update
from scr.training.external import (
    HISTORY,
    PRIOR,
    Calibration,
    dpo_loss,
    history_prompt,
    mg_return,
    preference_batches,
    rloo_samples,
)

MODES = [
    "eval",
    "sft",
    "continue",
    "terminal",
    "return",
    "immediate",
    "local",
    "shuffle",
    "reroll",
    "logical",
    "independent",
    "grid_raw",
    "grid_safe",
]


MODES.extend((*HISTORY, *PRIOR))


def rollout(batch, infer, uniforms=None, teacher=False, context=None):
    mem = [e["start"] for e in batch]
    texts = [[] for _ in batch]
    actions = [[] for _ in batch]
    for t in range(N):
        messages = [
            history_prompt(e, t, context) if context in HISTORY else prompt(e, m, t)
            for e, m in zip(batch, mem)
        ]
        if teacher:
            a = [e["truth"][t][e["events"][t][0]] for e in batch]
        else:
            p = infer(messages).softmax(-1)
            if uniforms is None:
                a = p.argmax(-1).tolist()
            else:
                a = ((p.cumsum(-1)[:, :2] < uniforms[:, t, None]).sum(1)).tolist()
        for i, e in enumerate(batch):
            texts[i].append(messages[i])
            actions[i].append(a[i])
            mem[i] = update(mem[i], e["events"][t][0], a[i])
    return texts, actions


def branch_costs(batch, actions, u, step, infer, mode):
    # Share the same suffix draws across candidates, including the sampled candidate.
    alternatives = []
    memory = []
    for e, a in zip(batch, actions):
        for x in range(3):
            alt = a.copy()
            alt[step] = x
            alternatives.append(alt)
            mem = e["start"]
            for t in range(step + 1):
                mem = update(mem, e["events"][t][0], alt[t])
            memory.append(mem)
    if mode in ("reroll", "logical", "independent", "grid_raw", "grid_safe"):
        # The sampled path is already available. Equal memory plus common
        # notices/draws implies identical future writes, so merge at first equality.
        original = [3 * i + a[step] for i, a in enumerate(actions)]
        for t in range(step + 1, N):
            pending = {}
            sampled = []
            for j, m in enumerate(memory):
                i = j // 3
                if mode != "independent" and m == memory[original[i]]:
                    sampled.append(actions[i][t])
                else:
                    key = (i, tuple(m), j if mode == "independent" else None)
                    pending.setdefault(key, []).append(j)
                    sampled.append(None)
            if pending:
                msgs = [prompt(batch[i], m, t) for i, m, _ in pending]
                p = infer(msgs).softmax(-1)
                draws = (
                    torch.rand(len(msgs), 1)
                    if mode == "independent"
                    else torch.stack([u[i, t] for i, _, _ in pending])[:, None]
                )
                choices = (p.cumsum(-1)[:, :2] < draws).sum(1).tolist()
                for indices, choice in zip(pending.values(), choices):
                    for j in indices:
                        sampled[j] = choice
            for j, a in enumerate(sampled):
                alternatives[j][t] = a
                memory[j] = update(memory[j], batch[j // 3]["events"][t][0], a)
    losses = []
    for j, alt in enumerate(alternatives):
        trace = replay(batch[j // 3], alt)
        end = step + 1 if mode == "immediate" else N
        losses.append(
            sum((1 - r["exact"] if mode == "logical" else r["loss"]) for r in trace[step:end]) / N
        )
    return torch.tensor(losses).reshape(-1, 3)


def objective(logits, labels, mode, value):
    if mode in ("sft", "continue", *HISTORY):
        return F.cross_entropy(logits, labels)
    if mode in ("return", "terminal", "mgpo"):
        logp = logits.log_softmax(-1).gather(1, labels[:, None]).flatten()
        return -(logp * value).mean()
    p = logits.softmax(-1)
    # Subtract the action mean for logging. This does not change the gradient.
    centered = value - value.mean(-1, keepdim=True)
    return (p * centered).sum(-1).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--context", choices=HISTORY)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--days", type=int, choices=[10, 30, 70], default=70)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--low-vram", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=768)
    args = parser.parse_args()
    if args.low_vram:
        args.batch = 2
    if args.original and args.mode not in ("eval", "sft"):
        parser.error("Original wording is reserved for the paired SFT comparison")
    if args.test and (args.mode != "eval" or args.smoke):
        parser.error("Test is for final evaluation only")
    if args.mode not in ("eval", "sft", *HISTORY) and not args.adapter:
        parser.error("Supply the common SFT adapter")
    if args.mode in HISTORY:
        args.context = args.mode
    if args.context and args.mode not in ("eval", *HISTORY):
        parser.error("History contexts only apply to history supervision or evaluation")
    if (
        args.batch < 1
        or (args.mode == "shuffle" and args.batch < 2)
        or (args.mode in ("sft", *HISTORY) and args.adapter)
    ):
        parser.error("Invalid batch or initial adapter")
    check()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required for model runs")
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = args.mode != "eval"
    arch, args.model_sha256 = identify(args.model)
    check_adapter(args.adapter, args.model_sha256, args.seed, args.smoke, revision(), train)
    tok, ids = tokenizer(args.model, args.max_tokens)
    args.architecture = arch
    args.action_ids = dict(zip("ABC", ids))
    torch.cuda.reset_peak_memory_stats()
    print(arch, args.action_ids, memory(), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = dict(
        vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        revision=revision(),
        manifest=json.loads((DATA / "manifest.json").read_bytes()),
    )
    (args.out / "config.json").write_text(json.dumps(cfg, default=str))
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16
    ).cuda()
    if model.config.model_type != arch:
        raise ValueError("Inconsistent architecture")
    if args.adapter:
        model = PeftModel.from_pretrained(
            model, args.adapter, is_trainable=train, local_files_only=True
        )
    elif train:
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.0,
            ),
        )
    model.eval()  # No dropout between rollout and log-probability recomputation.
    if train and args.low_vram:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.eval()
        if getattr(model.config, "attention_dropout", 0):
            raise ValueError("Low VRAM mode requires zero attention dropout")
    print("Loaded", memory(), flush=True)
    bs = args.batch
    forward_bs = 1 if args.low_vram else bs
    counts = dict(
        forward_prompts=0,
        backward_prompts=0,
        updates=0,
        preference_rows=0,
        input_tokens=0,
        max_input_tokens=0,
    )
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    @torch.no_grad()
    def infer(texts):
        counts["forward_prompts"] += len(texts)
        logits = torch.cat(
            [
                action_logits(model, tok, texts[j : j + forward_bs], ids, counts).cpu()
                for j in range(0, len(texts), forward_bs)
            ]
        )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite policy logits")
        return logits

    if train:
        rows = training_rows(args.original)
        if args.mode in ("grid_raw", "grid_safe"):
            rows = train_grid(rows, args.mode)
        plan = json.loads((DATA / "orders.json").read_bytes()).get(f"{args.seed}-{args.days}")
        if plan is None:
            plan = schedule(rows, args.days, args.seed)
        rows = [rows[i] for i in plan["indices"]]
        if args.smoke:
            rows = rows[: bs * 2]
        params = [p for p in model.parameters() if p.requires_grad]
        initial = args.mode in ("sft", *HISTORY)
        opt = torch.optim.AdamW(params, lr=1e-4 if initial else 1e-5, weight_decay=0.0)
        sft = initial or args.mode == "continue"
        rng = torch.Generator().manual_seed(args.seed)
        group_rng = torch.Generator().manual_seed(args.seed + 700)
        calibration = Calibration()
        positions = plan["positions"][: (len(rows) + bs - 1) // bs]
        (args.out / "selection.json").write_text(
            json.dumps(dict(indices=plan["indices"][: len(rows)], positions=positions))
        )
        if args.mode == "dpo":
            cache = preference_batches(rows, bs, args.seed, infer, rollout, branch_costs, positions)
        with (args.out / "steps.jsonl").open("w") as log:
            for i in range(0, len(rows), bs):
                batch = rows[i : i + bs]
                u = torch.rand(len(batch), N, generator=rng)
                step = positions[i // bs]
                if args.mode == "dpo":
                    texts, acts, ref, costs = cache[i // bs]
                    eligible = (costs.max(1).values - costs.min(1).values > 1e-7).sum().item()
                    counts["preference_rows"] += eligible
                    if not eligible:
                        continue
                else:
                    texts, acts = rollout(batch, infer, u, teacher=sft, context=args.context)
                steps = range(N) if initial else [step]
                opt.zero_grad(set_to_none=True)
                total = 0.0
                for t in steps:
                    value = None
                    if args.mode in ("terminal", "return"):
                        value = torch.tensor(
                            [credit(e, a, args.mode)[t] for e, a in zip(batch, acts)]
                        )
                    elif args.mode == "mgpo":
                        gains = torch.tensor([mg_return(e, a, t) for e, a in zip(batch, acts)])
                        value = calibration.advantage(gains, t)
                    elif args.mode == "rloo":
                        sampled, adv = rloo_samples(batch, acts, t, infer, group_rng)
                    elif not sft and args.mode != "dpo":
                        value = branch_costs(batch, acts, u, t, infer, args.mode)
                        if args.mode == "shuffle":
                            value = value.roll(1, 0)
                    if value is not None:
                        value = value.float().cuda()
                    logits = action_logits(model, tok, [x[t] for x in texts], ids, counts)
                    counts["backward_prompts"] += len(batch)
                    labels = torch.tensor([a[t] for a in acts], device="cuda")
                    if args.mode == "dpo":
                        loss = dpo_loss(logits, ref.cuda(), costs.cuda())
                    elif args.mode == "rloo":
                        loss = -(
                            logits.log_softmax(1).gather(1, sampled.cuda()) * adv.cuda()
                        ).mean()
                    else:
                        loss = objective(logits, labels, args.mode, value) / len(steps)
                    loss.backward()
                    total += loss.item()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                counts["updates"] += 1
                if i // bs % 50 == 0:
                    print("step", i // bs, memory(), flush=True)
                print(
                    json.dumps(
                        dict(
                            offset=i, step=step, loss=total, grad=float(norm), **memory(), **counts
                        )
                    ),
                    file=log,
                    flush=True,
                )
        if not counts["updates"]:
            raise RuntimeError("No optimizer updates; inspect preference ties")
        model.eval()
        model.save_pretrained(args.out / "adapter")
    rows = load("test" if args.test else "val")
    if args.smoke:
        rows = rows[:8]
    torch.cuda.synchronize()
    budget = dict(counts, train_seconds=time.perf_counter() - start_time if train else 0.0)

    def predict(items):
        predictions = []
        for i in range(0, len(items), bs):
            predictions.extend(rollout(items[i : i + bs], infer, context=args.context)[1])
        return predictions

    predictions = predict(rows)
    budget["normal_eval_tokens"] = counts["input_tokens"] - budget["input_tokens"]
    stats = summary(rows, predictions)
    if not args.smoke:
        split = "test" if args.test else "val"
        validate(split)
        stats["grid"] = score_grid(rows, split, predictions)
        if args.test:
            alt = [json.loads(line) for line in (DATA / "language.jsonl").read_bytes().splitlines()]
            lang = predict(alt)
            stats["language"] = summary(alt, lang)
            stats["combined"] = score_grid(alt, split, lang)
            if not args.context:
                stats["single"] = single_steps(infer)
            (args.out / "language_predictions.json").write_text(json.dumps(lang))
    stats["training_budget"] = budget
    stats.update(memory())
    stats["max_input_tokens"] = counts["max_input_tokens"]
    (args.out / "predictions.json").write_text(json.dumps(predictions))
    # Only a fully written metrics file marks a job as complete.
    staging = args.out / "metrics.json.tmp"
    staging.write_text(json.dumps(stats, indent=2))
    staging.replace(args.out / "metrics.json")
    print(stats["all"])


if __name__ == "__main__":
    try:
        main()
    except torch.cuda.OutOfMemoryError:
        print("CUDA OOM", memory(), "Use --low-vram with a new --root", file=sys.stderr)
        raise
