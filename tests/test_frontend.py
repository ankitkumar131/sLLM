"""CPU regression tests for the pre-split frontend scratch path."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sllm.scratch.frontend import prepare_code, prepare_frontend
from sllm.scratch.model import load_checkpoint
from sllm.scratch.tokenizer import BPE_SPECIALS, ByteBPETokenizer, load_tokenizer
from sllm.scratch.train import train_scratch


class FrontendTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train, self.val, self.out = (self.root / name for name in ("train", "val", "out"))
        self.train.mkdir()
        self.val.mkdir()
        self.code = "\tconst el = <button>Save</button>;\n" * 40
        self.held_out = ".onlyInValidation { display: grid; }\n" * 40
        (self.train / "ui.tsx").write_bytes(self.code.encode())
        (self.val / "ui.css").write_bytes(self.held_out.encode())

    def test_scope_dedupe_and_roundtrip(self):
        (self.train / "dupe.css").write_bytes(self.held_out.replace("\n", "\r\n").encode())
        (self.train / "node_modules").mkdir()
        for name in ("node_modules/ui.js", "ui.min.js", "backend.py", "ui.js.map"):
            (self.train / name).write_bytes(b"do not include")
        (self.train / "bundle.js").write_bytes(b"x" * 2049)
        (self.train / "bad.html").write_bytes(b"\xff")
        meta = prepare_frontend(self.train, self.val, self.out)
        self.assertEqual(meta["duplicates_removed"], 1)
        tokenizer = load_tokenizer(self.out / "tokenizer.json")
        self.assertEqual(tokenizer.to_dict(), ByteBPETokenizer.train([self.code], 4096).to_dict())
        for split, text in (("train", self.code), ("val", self.held_out)):
            ids = np.fromfile(self.out / f"{split}.bin", dtype=np.uint16).tolist()
            self.assertEqual(meta[f"{split}_files"], 1)
            self.assertEqual(meta[f"{split}_tokens"], len(ids))
            self.assertEqual(ids, tokenizer.encode(text, add_eot=True))
            self.assertEqual(tokenizer.decode(ids), text)
        manifest = (self.out / "manifest.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["path"] for row in manifest], ["ui.tsx", "ui.css"])
        text = "\tहैलो 🌐 café \n" + " ".join(BPE_SPECIALS)
        ids = tokenizer.encode(text)
        self.assertTrue(all(token >= len(BPE_SPECIALS) for token in ids))
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertEqual("".join(tokenizer.decode_stream(ids + [tokenizer.eot_id])), text)

    def test_disjoint_and_nonempty_splits(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            prepare_frontend(self.root, self.val, self.out)
        (self.train / "ui.tsx").write_bytes(self.held_out.encode())
        with self.assertRaisesRegex(ValueError, "No train documents"):
            prepare_frontend(self.train, self.val, self.out)
        self.assertFalse((self.out / "meta.json").exists())

    def test_domain_initialization_keeps_weights_and_resets_optimizer(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        prepare_frontend(self.train, self.val, self.out)
        base = self.root / "base.pt"
        options = {
            "block_size": 32, "batch_size": 1, "grad_accum": 1, "eval_iters": 1,
            "threads": 1, "device": "cpu",
        }
        train_scratch(self.out, base, n_layer=1, n_head=2, n_embd=16, max_steps=2, **options)
        sql = self.root / "sql"
        sql.mkdir()
        (sql / "q.sql").write_text("SELECT n FROM counts;\n" * 20)
        (sql / "check.py").write_text("def check(n): return n > 0\n" * 20)
        domain = self.root / "domain"
        meta = prepare_code(sql, self.val, domain, tokenizer_path=self.out / "tokenizer.json")
        self.assertEqual(meta["train_files"], 2)
        self.assertEqual(
            (domain / "tokenizer.json").read_bytes(), (self.out / "tokenizer.json").read_bytes()
        )
        fork = self.root / "fork.pt"
        # A zero LR lets us distinguish reuse of the exact base parameters from random init.
        result = train_scratch(domain, fork, init_from=base, max_steps=1, lr=0, **options)
        self.assertEqual(result["tokens"], 32)
        old = torch.load(base, weights_only=True)
        new = torch.load(fork, weights_only=True)
        self.assertEqual(new["step"], 1)
        self.assertEqual(old["step"], 2)
        torch.testing.assert_close(old["model_state"], new["model_state"], rtol=0, atol=0)
        self.assertEqual({v["step"].item() for v in new["extra"]["optimizer"]["state"].values()}, {1})
        with self.assertRaisesRegex(ValueError, "overwrite"):
            train_scratch(domain, base, init_from=base, **options)
        with self.assertRaisesRegex(ValueError, "Choose one"):
            train_scratch(domain, fork, resume=base, init_from=base, **options)
        prepare_code(sql, self.val, domain, vocab_size=260)
        with self.assertRaisesRegex(ValueError, "tokenizer does not match"):
            train_scratch(domain, fork, init_from=base, **options)

    def test_cpu_pretrain_and_resume(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        prepare_frontend(self.train, self.val, self.out)
        options = dict(
            data_dir=self.out, n_layer=1, n_head=2, n_embd=16, block_size=32,
            batch_size=2, grad_accum=2, max_steps=3, eval_interval=2, eval_iters=1,
            save_interval=2, device="cpu", threads=1,
        )
        first = train_scratch(out_path=self.root / "base.pt", **options)
        resumed = train_scratch(
            out_path=self.root / "second.pt", resume=self.root / "base-latest.pt", **options
        )
        self.assertEqual(first["tokens"], 3 * 2 * 2 * 32)
        self.assertEqual(resumed["tokens"], first["tokens"])
        model, tokenizer, _ = load_checkpoint(first["model"])
        other, restored, _ = load_checkpoint(resumed["model"])
        self.assertEqual(tokenizer.to_dict(), restored.to_dict())
        ids = torch.tensor([restored.encode("<input>")])
        torch.testing.assert_close(model(ids)[0], other(ids)[0], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
