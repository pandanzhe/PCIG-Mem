"""Offline chat formatting and constrained next-token scoring."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def render(tok, text):
    kwargs = {"enable_thinking": False} if tok.pcig_arch == "qwen3" else {}
    result = tok.apply_chat_template(
        [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True, **kwargs
    )
    if "<|im_start|>assistant" not in result:
        raise ValueError("Expected a Qwen assistant generation prompt")
    suffix = result.rsplit("<|im_start|>assistant", 1)[1].strip()
    if suffix and "".join(suffix.split()) != "<think></think>":
        raise ValueError("Unexpected assistant prefix or active thinking: " + repr(suffix[:100]))
    return result


def configure(tok, arch, limit=768):
    if arch not in ("qwen2", "qwen3") or not tok.chat_template:
        raise ValueError("Expected a Qwen2.5 or Qwen3 chat tokenizer")
    tok.pcig_arch = arch
    tok.pcig_limit = limit
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    prefix = render(tok, "仅回答一个大写字母。")

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    before = encode(prefix)
    ids = []
    for letter in "ABC":
        tokens = encode(letter)
        if (
            len(tokens) != 1
            or tokens[0] in tok.all_special_ids
            or tok.decode(tokens) != letter
            or encode(prefix + letter) != before + tokens
        ):
            raise ValueError(f"{letter} is not a single standalone answer token")
        ids.append(tokens[0])
    if len(set(ids)) != 3:
        raise ValueError("Duplicate action IDs")
    return ids


def tokenize(tok, texts):
    prompts = [render(tok, s) for s in texts]
    batch = tok(
        prompts, padding=True, truncation=False, add_special_tokens=False, return_tensors="pt"
    )
    lengths = batch.attention_mask.sum(1)
    actual = int(lengths.max())
    if actual > tok.pcig_limit:
        raise ValueError(f"Input {actual} tokens exceeds {tok.pcig_limit}, no truncation")
    return batch, lengths


def action_logits(model, tok, texts, ids, counts=None):
    batch, lengths = tokenize(tok, texts)
    if counts is not None:
        counts["input_tokens"] += int(lengths.sum())
        counts["max_input_tokens"] = max(counts["max_input_tokens"], int(lengths.max()))
    batch = batch.to("cuda")
    return model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
