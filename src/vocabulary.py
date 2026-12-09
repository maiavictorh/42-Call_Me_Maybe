"""Token table built from the model's vocabulary file.

The vocabulary file maps *token strings* to *token ids*.  Byte-level BPE
tokenizers (GPT-2, Qwen, ...) store tokens with a reversible byte->unicode
alphabet (for example a space is written as ``Ġ``), so the strings must be
converted back to real text before they can be compared with JSON syntax.
"""

import json
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

_NUMERIC = re.compile(r"^[0-9.\-]+$")
_ESCAPE_STARTERS = '"\\/bfnrt'


class VocabularyError(Exception):
    """Raised when the vocabulary file cannot be read or understood."""


def _bytes_to_unicode() -> Dict[int, str]:
    """Return the GPT-2 byte -> printable unicode character mapping."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(printable, chars)}


def feed_string(escaped: bool, text: str) -> Optional[bool]:
    """Advance the JSON-string state machine over ``text``.

    Args:
        escaped: True if the previous character was an unescaped backslash.
        text: Characters to append inside a JSON string literal.

    Returns:
        The new ``escaped`` flag, or None if ``text`` would make the string
        invalid (raw quote, raw control character, unknown escape).
    """
    for char in text:
        if escaped:
            if char not in _ESCAPE_STARTERS:
                return None
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"' or ord(char) < 0x20:
            return None
    return escaped


class Vocabulary:
    """Lookup tables describing which text every token id stands for."""

    def __init__(self, path: str) -> None:
        """Load and index the vocabulary.

        Args:
            path: Path of the JSON vocabulary file.

        Raises:
            VocabularyError: If the file is missing or malformed.
        """
        raw = self._load(path)
        decoder = {v: k for k, v in _bytes_to_unicode().items()}
        self.id_to_text: Dict[int, str] = {}
        self.text_to_id: Dict[str, int] = {}
        for token, token_id in raw.items():
            text = self._token_text(token, decoder)
            if text is None or text == "":
                continue
            self.id_to_text[token_id] = text
            self.text_to_id.setdefault(text, token_id)
        if not self.id_to_text:
            raise VocabularyError("vocabulary file contains no usable token")
        self.size = max(self.id_to_text) + 1
        self._build_indexes()
        self._prefix_cache: Dict[str, List[int]] = {}
        self._escape_cache: Dict[bool, List[int]] = {}

    @staticmethod
    def _load(path: str) -> Dict[str, int]:
        """Read ``{token: id}`` from a vocab.json or tokenizer.json file."""
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as err:
            raise VocabularyError(
                f"cannot read vocabulary file '{path}': {err}"
            ) from err
        if isinstance(data, dict) and isinstance(data.get("model"), dict):
            data = data["model"].get("vocab", {})
        if not isinstance(data, dict):
            raise VocabularyError("vocabulary file must hold a JSON object")
        try:
            return {str(k): int(v) for k, v in data.items()}
        except (TypeError, ValueError) as err:
            raise VocabularyError(f"invalid token id: {err}") from err

    @staticmethod
    def _token_text(token: str, decoder: Dict[str, int]) -> Optional[str]:
        """Convert a byte-level token string into real text, if possible.

        Tokens that are only a fragment of a multi-byte UTF-8 character
        cannot be represented as text and are returned as None.
        """
        try:
            raw = bytes(decoder[ch] for ch in token)
        except KeyError:
            return token
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return None

    def _build_indexes(self) -> None:
        """Pre-compute the token subsets used by the constraints."""
        self.safe_mask = np.zeros(self.size, dtype=bool)
        self.numeric_ids: List[int] = []
        self.backslash_ids: List[int] = []
        self.quote_ids: List[Tuple[int, str]] = []
        self.escape_start_ids: List[int] = []
        for token_id, text in self.id_to_text.items():
            if _NUMERIC.match(text):
                self.numeric_ids.append(token_id)
            if text[0] == '"':
                self.quote_ids.append((token_id, text[1:]))
            if "\\" in text:
                self.backslash_ids.append(token_id)
            if text[0] in _ESCAPE_STARTERS:
                self.escape_start_ids.append(token_id)
            if "\\" not in text and feed_string(False, text) is False:
                self.safe_mask[token_id] = True

    def ids_starting_with(self, char: str) -> List[int]:
        """Return the ids of every token whose text starts with ``char``."""
        if char not in self._prefix_cache:
            self._prefix_cache[char] = [
                i for i, t in self.id_to_text.items() if t.startswith(char)
            ]
        return self._prefix_cache[char]

    def escape_ids(self, escaped: bool) -> List[int]:
        """Return ids that keep a JSON string valid from a given state.

        Only tokens involving backslashes (or following one) are listed;
        ordinary text tokens are covered by ``safe_mask``.
        """
        if escaped not in self._escape_cache:
            pool = self.escape_start_ids if escaped else self.backslash_ids
            self._escape_cache[escaped] = [
                i
                for i in pool
                if feed_string(escaped, self.id_to_text[i]) is not None
            ]
        return self._escape_cache[escaped]
