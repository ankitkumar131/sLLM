"""A character-level tokenizer built from scratch (no tokenizer library)."""

from __future__ import annotations

import json
from pathlib import Path

SPECIAL_TOKENS = ["<|endoftext|>", "<|unk|>"]


class CharTokenizer:
    """Maps characters to ids using a vocabulary learned from a corpus.

    The vocabulary is sorted for determinism. Two special ids are appended:
    EOT marks document boundaries and UNK maps characters unseen at train time.
    """

    def __init__(self, chars: str, specials: list[str] | None = None):
        unique = sorted(set(chars))
        if not unique:
            raise ValueError("Tokenizer vocabulary is empty")
        self.chars = "".join(unique)
        self.specials = list(specials or SPECIAL_TOKENS)
        self.stoi = {ch: index for index, ch in enumerate(self.chars)}
        base = len(self.chars)
        self.special_to_id = {
            token: base + index for index, token in enumerate(self.specials)
        }
        self.id_to_special = {value: key for key, value in self.special_to_id.items()}
        self.eot_id = self.special_to_id.get("<|endoftext|>", base)
        self.unk_id = self.special_to_id.get("<|unk|>", base)
        self.vocab_size = base + len(self.specials)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(text)

    def encode(self, text: str, add_eot: bool = False, strict: bool = False) -> list[int]:
        if strict:
            unknown = sorted({ch for ch in text if ch not in self.stoi})
            if unknown:
                raise ValueError(f"Characters outside vocabulary: {unknown!r}")
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]
        if add_eot:
            ids.append(self.eot_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        pieces: list[str] = []
        for token in ids:
            token = int(token)
            if 0 <= token < len(self.chars):
                pieces.append(self.chars[token])
            elif not skip_special:
                pieces.append(self.id_to_special.get(token, ""))
        return "".join(pieces)

    def to_dict(self) -> dict:
        return {"type": "char", "chars": self.chars, "specials": self.specials}

    @classmethod
    def from_dict(cls, payload: dict) -> "CharTokenizer":
        if payload.get("type") != "char":
            raise ValueError(f"Unsupported tokenizer type: {payload.get('type')!r}")
        return cls(payload["chars"], payload.get("specials"))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
