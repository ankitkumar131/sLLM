"""Corpus-trained character and byte-BPE tokenizers. No external vocabularies."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

EOT = "<|endoftext|>"
SPECIAL_TOKENS = [EOT, "<|unk|>"]
BPE_SPECIALS = [EOT, "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]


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
        self.eot_id = self.special_to_id.get(EOT, base)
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

    def decode_stream(self, ids: Iterable[int]) -> Iterator[str]:
        for token in ids:
            if piece := self.decode([token]):
                yield piece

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


class ByteBPETokenizer:
    """Byte-level BPE with a full byte alphabet, no normalization and no UNK."""

    def __init__(self, backend):
        self.backend = backend
        # Treat marker strings in source code as ordinary text. This setting
        # isn't serialized by tokenizers, so set it also after checkpoint load.
        self.backend.encode_special_tokens = True
        self.vocab_size = backend.get_vocab_size()
        self.eot_id = backend.token_to_id(EOT)
        if self.eot_id is None:
            raise ValueError("BPE tokenizer has no document boundary token")

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> "ByteBPETokenizer":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        if not 256 + len(BPE_SPECIALS) <= vocab_size <= 65535:
            raise ValueError("Byte BPE needs 260–65535 vocabulary entries for uint16")
        backend = Tokenizer(models.BPE())
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=BPE_SPECIALS,
            vocab_size=vocab_size,
            min_frequency=2,
            max_token_length=32,
            show_progress=False,
        )
        backend.train_from_iterator(texts, trainer=trainer)
        return cls(backend)

    def encode(self, text: str, add_eot: bool = False) -> list[int]:
        ids = self.backend.encode(text, add_special_tokens=False).ids
        if add_eot:
            ids.append(self.eot_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self.backend.decode(ids, skip_special_tokens=skip_special)

    def decode_stream(self, ids: Iterable[int]) -> Iterator[str]:
        # A single UTF-8 character may span several generated tokens.
        from tokenizers.decoders import DecodeStream

        stream = DecodeStream(skip_special_tokens=True)
        for token in ids:
            if piece := stream.step(self.backend, token):
                yield piece

    def to_dict(self) -> dict:
        return {"type": "byte_bpe", "backend": json.loads(self.backend.to_str())}


ScratchTokenizer = CharTokenizer | ByteBPETokenizer


def tokenizer_from_dict(payload: dict) -> ScratchTokenizer:
    if payload.get("type") == "byte_bpe":
        from tokenizers import Tokenizer

        return ByteBPETokenizer(Tokenizer.from_str(json.dumps(payload["backend"])))
    return CharTokenizer.from_dict(payload)


def load_tokenizer(path: str | Path) -> ScratchTokenizer:
    return tokenizer_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
