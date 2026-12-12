"""Plain-python smoke tests for the from-scratch track.

Run directly:  .\\.venv\\Scripts\\python.exe tests\\test_scratch.py
No pytest dependency required (pytest also collects test_* functions).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sllm.scratch.data import prepare_corpus
from sllm.scratch.model import (
    GPT,
    GPTConfig,
    generate,
    load_checkpoint,
    save_checkpoint,
)
from sllm.scratch.prompting import build_inference_prompt
from sllm.scratch.sft import _collate, encode_example
from sllm.scratch.output import safe_text
from sllm.scratch.tokenizer import CharTokenizer


def test_tokenizer_roundtrip() -> None:
    tokenizer = CharTokenizer("abc \n#")
    text = "abc #\n"
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    assert tokenizer.eot_id not in ids
    assert tokenizer.decode([tokenizer.eot_id]) == ""
    assert tokenizer.decode([tokenizer.eot_id], skip_special=False) == "<|endoftext|>"
    assert tokenizer.eot_id not in tokenizer.encode("<|endoftext|>")
    assert tokenizer.encode("\u2603") == [tokenizer.unk_id]
    assert tokenizer.encode(text, add_eot=True)[-1] == tokenizer.eot_id
    restored = CharTokenizer.from_dict(tokenizer.to_dict())
    assert restored.decode(restored.encode(text)) == text


def test_model_forward_backward() -> None:
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32)
    model = GPT(config)
    x = torch.randint(0, 32, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 32)
    assert loss is not None and loss.ndim == 0
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert model.num_parameters() > 0


def test_generation_and_checkpoint() -> None:
    torch.manual_seed(1)
    tokenizer = CharTokenizer("abcdef ")
    config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=32, n_layer=1, n_head=2, n_embd=16)
    model = GPT(config)
    idx = torch.tensor([tokenizer.encode("a")])
    tokens = list(generate(model, idx, max_new_tokens=8, temperature=0.5, top_k=10, top_p=0.9))
    assert len(tokens) == 8
    assert all(0 <= token < tokenizer.vocab_size for token in tokens)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.pt"
        save_checkpoint(path, model, tokenizer, step=3, val_loss=1.5)
        loaded, loaded_tokenizer, payload = load_checkpoint(path)
        assert payload["step"] == 3
        assert loaded_tokenizer.decode(loaded_tokenizer.encode("abc")) == "abc"
        x = torch.randint(0, tokenizer.vocab_size, (1, 8))
        before, _ = loaded(x)
        after, _ = model(x)
        assert torch.allclose(before, after)


def test_sft_masking() -> None:
    tokenizer = CharTokenizer("abcdef \n#")
    messages = [
        {"role": "user", "content": "def add"},
        {"role": "assistant", "content": "abc"},
    ]
    ids, labels = encode_example(messages, tokenizer, max_len=128)
    assert len(ids) == len(labels)
    prompt = "### User\ndef add\n\n"
    prompt_len = len(tokenizer.encode(prompt))
    assert all(label == -100 for label in labels[:prompt_len])
    assert any(label != -100 for label in labels[prompt_len:])
    assert labels[-1] == tokenizer.eot_id
    # The last header logit predicts the first answer token. Keep the EOT
    # target for each complete example but never train on padding.
    x, y = _collate([(ids, labels), (ids[:-1], labels[:-1])], tokenizer.eot_id)
    answer_at = next(i for i, label in enumerate(labels) if label != -100)
    assert x[0].tolist() == ids[:-1]
    assert y[0].tolist() == labels[1:]
    assert y[0, answer_at - 1] == tokenizer.stoi["a"]
    assert y[0, -1] == tokenizer.eot_id and y[1, -1] == -100

    prompt_text = build_inference_prompt("sys", "question")
    assert prompt_text.endswith("### Assistant\n")

    long_messages = [
        {"role": "system", "content": "s" * 400},
        {"role": "user", "content": "u" * 400},
        {"role": "assistant", "content": "a" * 400},
    ]
    long_ids, long_labels = encode_example(long_messages, tokenizer, max_len=128)
    assert len(long_ids) == len(long_labels) == 128
    header = tokenizer.encode("### Assistant\n")
    header_at = next(
        index
        for index in range(len(long_ids) - len(header) + 1)
        if long_ids[index : index + len(header)] == header
    )
    assert all(label == -100 for label in long_labels[: header_at + len(header)])
    assert any(label != -100 for label in long_labels[header_at + len(header) :])
    assert long_labels[-1] == tokenizer.eot_id


def test_corpus_prepare_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "corpus"
        root.mkdir()
        (root / "a.py").write_bytes(b"def foo():\r\n    return 1\r\n" * 20)
        (root / "b.py").write_text("def bar(x):\n    return x + 2\n" * 20, encoding="utf-8")
        (root / "skip.bin").write_bytes(b"\x00\x01\x02")
        ignored_dir = root / "data" / "scratch"
        ignored_dir.mkdir(parents=True)
        (ignored_dir / "ignored.py").write_text("x" * 400, encoding="utf-8")
        out = Path(tmp) / "prepared"
        meta = prepare_corpus(
            paths=[root],
            out_dir=out,
            max_mb=1,
            max_file_kb=64,
            val_fraction=0.05,
            verbose=False,
        )
        assert meta["train_tokens"] > 0
        assert meta["val_tokens"] > 0
        train = np.fromfile(out / "train.bin", dtype=np.uint16)
        val = np.fromfile(out / "val.bin", dtype=np.uint16)
        assert len(train) == meta["train_tokens"]
        assert len(val) == meta["val_tokens"]
        tokenizer = CharTokenizer.load(out / "tokenizer.json")
        assert "\r" not in tokenizer.chars
        assert int(train.max()) < tokenizer.vocab_size
        saved_meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        assert saved_meta["format"] == "sllm-scratch-corpus-v1"
        assert all("ignored" not in name for name in saved_meta["sources"])


def test_safe_text_for_legacy_console() -> None:
    class AsciiStdout:
        encoding = "ascii"

    original = sys.stdout
    sys.stdout = AsciiStdout()  # type: ignore[assignment]
    try:
        assert safe_text("def f():\n    return 1\n") == "def f():\n    return 1\n"
        assert safe_text("box \u2502\n") == "box ?\n"
        assert "".join(safe_text("a\u2502b").split()) in {"a?b", "a b"}
    finally:
        sys.stdout = original


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
