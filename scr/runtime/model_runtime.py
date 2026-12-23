import hashlib
import json
import re

from scr.paths import DATA
from scr.runtime.action_scoring import configure, tokenize


def identify(path):
    config = json.loads((path / "config.json").read_bytes())
    arch = config["model_type"]
    if arch not in {"qwen2", "qwen3"}:
        raise ValueError("Unsupported model_type: " + arch)
    digest = hashlib.sha256()
    weights = sorted(path.glob("*.safetensors"))
    if not weights:
        raise ValueError("Expected local safetensors weights")
    if (path / "adapter_config.json").exists():
        raise ValueError("Pass the base model directory, not a LoRA adapter")
    static = sorted(p for p in path.iterdir() if p.suffix in {".json", ".jinja", ".txt", ".model"})
    for p in static + weights:
        digest.update(p.name.encode())
        with p.open("rb") as f:
            while chunk := f.read(4 * 1024 * 1024):
                digest.update(chunk)
    return arch, digest.hexdigest()


def directory(model, digest):
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", model.name) + "-" + digest[:12]


def tokenizer(path, limit):
    from transformers import AutoTokenizer

    cfg = json.loads((path / "config.json").read_bytes())
    if not 1 <= limit <= cfg["max_position_embeddings"]:
        raise ValueError("Invalid token limit for this context window")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    ids = configure(tok, cfg["model_type"], limit)
    if max(ids) >= cfg["vocab_size"]:
        raise ValueError("Token IDs outside model vocabulary")
    return tok, ids


def check_adapter(adapter, digest, seed, smoke, revision, training):
    if adapter is None:
        return
    cfg = json.loads((adapter.parent / "config.json").read_bytes())
    if (
        cfg.get("model_sha256") != digest
        or cfg.get("revision") != revision
        or cfg["seed"] != seed
        or cfg["smoke"] != smoke
        or (training and (cfg["mode"] != "sft" or cfg.get("original")))
        or not (adapter / "adapter_model.safetensors").is_file()
        or not (adapter.parent / "metrics.json").is_file()
    ):
        raise ValueError("Adapter and model, seed, source SFT or revision do not match")


def preflight(path, limit):
    from scr.inputs.wording import training_rows
    from scr.task import N, load, prompt
    from scr.training.external import history_prompt

    tok, ids = tokenizer(path, limit)
    print("architecture", tok.pcig_arch, "action IDs", dict(zip("ABC", ids)))
    for name, rows in [
        ("train", training_rows()),
        ("original", load("train")),
        ("val", load("val")),
        ("test", load("test")),
        ("language", [json.loads(s) for s in (DATA / "language.jsonl").read_bytes().splitlines()]),
    ]:
        for mode in ("ledger", "history", "lookup"):
            lengths = []
            buffer = []
            for e in rows:
                for t in range(N):
                    old = e["truth"][t - 1] if t else e["start"]
                    buffer.append(
                        prompt(e, old, t) if mode == "ledger" else history_prompt(e, t, mode)
                    )
                if len(buffer) >= 96:
                    lengths.extend(tokenize(tok, buffer)[1].tolist())
                    buffer = []
            if buffer:
                lengths.extend(tokenize(tok, buffer)[1].tolist())
            print(
                name,
                mode,
                len(lengths),
                "max",
                max(lengths),
                "p95",
                sorted(lengths)[int(0.95 * len(lengths))],
                flush=True,
            )


def memory():
    import torch

    free, total = torch.cuda.mem_get_info()
    return {
        k: round(v / 2**30, 3)
        for k, v in dict(
            free_GiB=free,
            total_GiB=total,
            allocated_GiB=torch.cuda.memory_allocated(),
            reserved_GiB=torch.cuda.memory_reserved(),
            peak_GiB=torch.cuda.max_memory_allocated(),
            peak_reserved_GiB=torch.cuda.max_memory_reserved(),
        ).items()
    }
