"""CPU checks without model weights or network access."""

import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scr.run import schedule_jobs
from scr.runtime.action_scoring import configure, tokenize
from scr.runtime.model_runtime import check_adapter, directory, identify, preflight


class Fake:
    chat_template = "chat"
    all_special_ids = ()
    pad_token_id = 0
    suffix = ""

    def apply_chat_template(self, messages, **kwargs):
        self.options = kwargs
        return messages[0]["content"] + "<|im_start|>assistant\n" + self.suffix

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))

    def __call__(self, prompts, **kwargs):
        assert not kwargs["truncation"]
        return SimpleNamespace(attention_mask=torch.tensor([[len(x)] for x in prompts]))


class Runtime(unittest.TestCase):
    def test_template(self):
        tok = Fake()
        configure(tok, "qwen2")
        self.assertNotIn("enable_thinking", tok.options)
        for tok.suffix in ("", "<think>\n\n</think>\n\n"):
            self.assertEqual(configure(tok, "qwen3"), [65, 66, 67])
            self.assertIs(tok.options["enable_thinking"], False)
        tok.suffix = "<think>\n"
        with self.assertRaises(ValueError):
            configure(tok, "qwen3")

    def test_reject(self):
        tok = Fake()
        configure(tok, "qwen3", 30)
        with self.assertRaisesRegex(ValueError, "no truncation"):
            tokenize(tok, ["x" * 40])
        tok.encode = lambda s, **kw: [65, 66] if s == "A" else list(map(ord, s))
        with self.assertRaisesRegex(ValueError, "standalone"):
            configure(tok, "qwen3")

    def test_schedule(self):
        barrier = Barrier(2, timeout=5)
        ready = Event()
        seen = {}

        def execute(cmd, check, env):
            name = cmd[1]
            seen[name] = env["CUDA_VISIBLE_DEVICES"]
            if name == "rl":
                self.assertTrue(ready.is_set())
            else:
                barrier.wait()
                if name == "sft":
                    ready.set()

        schedule_jobs(
            [
                ["--out", "sft"],
                ["--out", "rl", "--adapter", str(Path("sft") / "adapter")],
                ["--out", "history"],
            ],
            ["0", "1"],
            execute,
        )
        self.assertNotEqual(seen["sft"], seen["history"])
        self.assertIn("rl", seen)

    def test_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text('{"model_type":"qwen3"}')
            weights = model / "model.safetensors"
            weights.write_bytes(b"one")
            _, digest = identify(model)
            weights.write_bytes(b"two")
            _, other = identify(model)
            self.assertNotEqual(directory(model, digest), directory(model, other))
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").touch()
            (root / "metrics.json").write_text("{}")
            (root / "config.json").write_text(
                json.dumps(
                    dict(
                        model_sha256=digest,
                        revision="r",
                        seed=17,
                        smoke=False,
                        mode="sft",
                        original=False,
                    )
                )
            )
            check_adapter(adapter, digest, 17, False, "r", True)
            for bad in [
                (other, 17, False, "r"),
                (digest, 27, False, "r"),
                (digest, 17, True, "r"),
                (digest, 17, False, "v2"),
            ]:
                with self.assertRaises(ValueError):
                    check_adapter(adapter, *bad, True)

    def test_inputs(self):
        tok = Fake()
        with patch(
            "scr.runtime.model_runtime.tokenizer",
            return_value=(tok, configure(tok, "qwen3", 10000)),
        ):
            preflight(None, 10000)


if __name__ == "__main__":
    unittest.main()
