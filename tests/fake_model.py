"""A tiny fake language model used to test the decoder offline."""

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from src.vocabulary import _bytes_to_unicode

EXTRA_TOKENS = ["fn_", "add", "_numbers", "greet", "hello", " world", "12"]


class FakeModel:
    """Byte-level model whose logits follow an optional scripted target.

    With ``target`` set it behaves like an ideal model that wants to write
    that text; with ``target=None`` the logits are random noise.
    """

    def __init__(
        self, folder: str, target: Optional[str] = None, seed: int = 0
    ) -> None:
        """Write a vocabulary file in ``folder`` and prepare the model."""
        mapping = _bytes_to_unicode()
        self.vocab: Dict[str, int] = {}
        self.texts: List[bytes] = []
        for byte in range(256):
            self.vocab[mapping[byte]] = len(self.texts)
            self.texts.append(bytes([byte]))
        for extra in EXTRA_TOKENS:
            raw = extra.encode()
            self.vocab["".join(mapping[b] for b in raw)] = len(self.texts)
            self.texts.append(raw)
        self.path = os.path.join(folder, "vocab.json")
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(self.vocab, handle)
        self.target = target
        self.rng = np.random.default_rng(seed)

    def get_path_to_vocab_file(self) -> str:
        """Return the vocabulary path."""
        return self.path

    def encode(self, text: str) -> Any:
        """Greedy longest-match tokenizer returning a (1, n) array."""
        raw = text.encode()
        ids: List[int] = []
        pos = 0
        while pos < len(raw):
            for size in range(min(8, len(raw) - pos), 0, -1):
                chunk = raw[pos:pos + size]
                if chunk in self.texts:
                    ids.append(self.texts.index(chunk))
                    pos += size
                    break
        return np.array([ids])

    def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
        """Return random logits, or logits that follow the target."""
        logits = self.rng.normal(size=len(self.texts))
        if self.target is None:
            return list(logits)
        context = b"".join(self.texts[i] for i in input_ids).decode(
            "utf-8", errors="ignore"
        )
        target = self.target
        done = 0
        for size in range(len(target), 0, -1):
            if context.endswith(target[:size]):
                done = size
                break
        rest = target[done:].encode()
        for index, text in enumerate(self.texts):
            if rest.startswith(text):
                logits[index] += 10 + len(text)
        return list(logits)
