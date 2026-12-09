"""Constrained decoding: generate JSON that is valid by construction.

The decoder owns the token context.  Whenever the *structure* of the output
is known (``{"name": "``, key names, braces, commas) the text is appended
directly.  Whenever a *decision* is needed (which function, which value) the
model is asked for its logits, every token that would break the grammar is
masked out (logit = -inf) and the best remaining token is taken.
"""

import json
import re
from typing import Any, Dict, List, Optional, Protocol, Sequence, Union

import numpy as np
from numpy.typing import NDArray

from .models import FunctionDefinition, ParameterSpec
from .vocabulary import Vocabulary, feed_string

MAX_NUMBER_CHARS = 24
MAX_STRING_TOKENS = 160

_NUM_PREFIX = re.compile(r"^-?$|^-?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?$")
_NUM_COMPLETE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
_INT_PREFIX = re.compile(r"^-?$|^-?(?:0|[1-9][0-9]*)$")
_INT_COMPLETE = re.compile(r"^-?(?:0|[1-9][0-9]*)$")


IdList = Union[Sequence[int], NDArray[np.int64]]


class DecodingError(Exception):
    """Raised when the decoder cannot produce a value for a request."""


class LanguageModel(Protocol):
    """Subset of ``llm_sdk.Small_LLM_Model`` used by the decoder."""

    def get_logits_from_input_ids(self, input_ids: List[int]) -> List[float]:
        """Return next-token logits for the given context."""

    def get_path_to_vocab_file(self) -> str:
        """Return the path of the vocabulary JSON file."""

    def encode(self, text: str) -> Any:
        """Return the token ids of ``text`` as a tensor-like object."""


class ConstrainedDecoder:
    """Greedy token-by-token decoder restricted to a JSON function call."""

    def __init__(self, model: LanguageModel, vocab: Vocabulary) -> None:
        """Create a decoder.

        Args:
            model: Language model exposing logits and an encoder.
            vocab: Token table built from the model's vocabulary file.
        """
        self.model = model
        self.vocab = vocab
        self.ids: List[int] = []
        self.forward_calls = 0

    # ------------------------------------------------------------------
    # Context handling
    # ------------------------------------------------------------------
    def reset(self, prompt_text: str) -> None:
        """Start a new generation from ``prompt_text``."""
        self.ids = []
        self.append_text(prompt_text)

    def append_text(self, text: str) -> None:
        """Tokenize ``text`` and add it to the context (no model call)."""
        if not text:
            return
        encoded = self.model.encode(text)
        flat = encoded.flatten().tolist()
        self.ids.extend(int(i) for i in flat)

    def _logits(self) -> NDArray[np.float64]:
        """Run the model on the current context."""
        self.forward_calls += 1
        raw = self.model.get_logits_from_input_ids(list(self.ids))
        return np.asarray(raw, dtype=np.float64)

    @staticmethod
    def _valid(
        logits: NDArray[np.float64], allowed: IdList
    ) -> NDArray[np.int64]:
        """Return ``allowed`` as an array without ids outside the logits."""
        ids = np.asarray(allowed, dtype=np.int64)
        return ids[ids < len(logits)]

    @classmethod
    def _best(
        cls, logits: NDArray[np.float64], allowed: IdList
    ) -> Optional[int]:
        """Return the allowed id with the highest logit (None if empty)."""
        ids = cls._valid(logits, allowed)
        if ids.size == 0:
            return None
        return int(ids[np.argmax(logits[ids])])

    @classmethod
    def _score(cls, logits: NDArray[np.float64], allowed: IdList) -> float:
        """Return the best logit among ``allowed`` (-inf if none)."""
        ids = cls._valid(logits, allowed)
        if ids.size == 0:
            return float("-inf")
        return float(np.max(logits[ids]))

    # ------------------------------------------------------------------
    # Literals: function names, booleans, null, enums
    # ------------------------------------------------------------------
    def choose_literal(
        self, options: Sequence[str], stop_char: Optional[str] = None
    ) -> str:
        """Let the model pick one of ``options`` token by token.

        Only tokens that keep the generated text a prefix of some option are
        allowed.  If one option is a prefix of another, the token starting
        with ``stop_char`` (the text that follows the literal) lets the
        model end the shorter option.

        Args:
            options: The complete strings the output may be.
            stop_char: First character of the text that follows the literal.

        Returns:
            The chosen option.
        """
        if not options:
            raise DecodingError("no option to choose from")
        typed = ""
        while True:
            longer = [o for o in options if len(o) > len(typed)
                      and o.startswith(typed)]
            if typed in options and not longer:
                return typed
            allowed = self._literal_tokens(typed, longer)
            stop_ids: List[int] = []
            if typed in options and stop_char:
                stop_ids = self.vocab.ids_starting_with(stop_char)
            if not allowed and not stop_ids:
                if typed in options:
                    return typed
                raise DecodingError("tokenizer cannot spell the options")
            if len(allowed) == 1 and not stop_ids:
                token_id = allowed[0]
            else:
                logits = self._logits()
                if stop_ids and self._score(logits, stop_ids) >= self._score(
                    logits, allowed
                ):
                    return typed
                best = self._best(logits, allowed)
                if best is None:
                    return typed
                token_id = best
            self.ids.append(token_id)
            typed += self.vocab.id_to_text[token_id]

    def _literal_tokens(self, typed: str, longer: List[str]) -> List[int]:
        """Ids of tokens that extend ``typed`` towards one of ``longer``."""
        found: set[int] = set()
        for option in longer:
            rest = option[len(typed):]
            for end in range(1, len(rest) + 1):
                token_id = self.vocab.text_to_id.get(rest[:end])
                if token_id is not None:
                    found.add(token_id)
        return sorted(found)

    # ------------------------------------------------------------------
    # Numbers
    # ------------------------------------------------------------------
    def generate_number(self, integer: bool, stop_char: str) -> Any:
        """Generate a JSON number.

        Args:
            integer: Restrict the grammar to integers.
            stop_char: First character of the text following the number
                (``,`` or ``}``); the model "chooses" it to end the number.

        Returns:
            An ``int`` or a ``float``.
        """
        prefix = _INT_PREFIX if integer else _NUM_PREFIX
        complete = _INT_COMPLETE if integer else _NUM_COMPLETE
        stop_ids = self.vocab.ids_starting_with(stop_char)
        typed = ""
        while len(typed) < MAX_NUMBER_CHARS:
            allowed = [
                i
                for i in self.vocab.numeric_ids
                if prefix.match(typed + self.vocab.id_to_text[i])
                and len(typed) + len(self.vocab.id_to_text[i])
                <= MAX_NUMBER_CHARS
            ]
            can_stop = bool(complete.match(typed))
            if not allowed:
                break
            logits = self._logits()
            best = self._best(logits, allowed)
            if can_stop and (
                best is None
                or self._score(logits, stop_ids) >= logits[best]
            ):
                break
            if best is None:
                break
            self.ids.append(best)
            typed += self.vocab.id_to_text[best]
        return self._finalize_number(typed, integer)

    @staticmethod
    def _finalize_number(typed: str, integer: bool) -> Any:
        """Repair an unfinished number (cap reached) and convert it."""
        text = typed.rstrip(".")
        if text in ("", "-"):
            text = "0"
        return int(text) if integer else float(text)

    # ------------------------------------------------------------------
    # Strings
    # ------------------------------------------------------------------
    def generate_string(self, closers: str) -> str:
        """Generate the content of a JSON string (opening quote already in).

        The model ends the string by choosing a token that starts with ``"``
        and whose remainder (if any) starts with one of ``closers``.

        Args:
            closers: Characters allowed right after the closing quote.

        Returns:
            The decoded string value.
        """
        raw = ""
        escaped = False
        close_ids = [
            i for i, rest in self.vocab.quote_ids
            if rest == "" or rest[0] in closers
        ]
        for _ in range(MAX_STRING_TOKENS):
            logits = self._logits()
            allowed = self._string_tokens(logits, escaped)
            close_score = (
                -np.inf if escaped else self._score(logits, close_ids)
            )
            best = self._best(logits, allowed)
            if best is None or close_score >= logits[best]:
                if escaped:
                    raw = raw[:-1]
                break
            self.ids.append(best)
            raw += self.vocab.id_to_text[best]
            escaped_now = feed_string(False, raw)
            escaped = bool(escaped_now)
        else:
            if escaped:
                raw = raw[:-1]
        try:
            value = json.loads('"' + raw + '"')
        except json.JSONDecodeError:
            return raw
        return str(value)

    def _string_tokens(
        self, logits: NDArray[np.float64], escaped: bool
    ) -> NDArray[np.int64]:
        """Ids that keep the string valid from the current state."""
        if escaped:
            return np.asarray(self.vocab.escape_ids(True), dtype=np.int64)
        size = min(len(logits), len(self.vocab.safe_mask))
        safe = np.flatnonzero(self.vocab.safe_mask[:size]).astype(np.int64)
        extra = np.asarray(self.vocab.escape_ids(False), dtype=np.int64)
        return np.concatenate([safe, extra])

    # ------------------------------------------------------------------
    # Whole function call
    # ------------------------------------------------------------------
    def generate_call(
        self, functions: Sequence[FunctionDefinition]
    ) -> Dict[str, Any]:
        """Generate ``{"name": ..., "parameters": {...}}`` for the context.

        The context must already contain the prompt; this method appends the
        JSON skeleton and lets the model fill every decision point.

        Args:
            functions: Functions the model may choose from.

        Returns:
            A dict with the chosen function ``name`` and its ``parameters``.
        """
        by_name = {f.name: f for f in functions}
        self.append_text('{"name": "')
        name = self.choose_literal(list(by_name), stop_char='"')
        function = by_name[name]
        self.append_text('", "parameters": {')
        values: Dict[str, Any] = {}
        keys = list(function.parameters)
        for index, key in enumerate(keys):
            spec = function.parameters[key]
            last = index == len(keys) - 1
            self.append_text(json.dumps(key) + ": ")
            values[key] = self._generate_value(spec, last)
            if not last:
                self.append_text(", ")
        self.append_text("}}")
        return {"name": name, "parameters": values}

    def _generate_value(self, spec: ParameterSpec, last: bool) -> Any:
        """Generate one parameter value according to its schema."""
        follow = "}" if last else ","
        if spec.enum:
            options = [json.dumps(v) for v in spec.enum]
            return json.loads(self.choose_literal(options, stop_char=follow))
        if spec.type == "number":
            return self.generate_number(False, follow)
        if spec.type == "integer":
            return self.generate_number(True, follow)
        if spec.type == "boolean":
            return self.choose_literal(["true", "false"]) == "true"
        if spec.type == "null":
            self.choose_literal(["null"])
            return None
        if spec.type == "string":
            self.append_text('"')
            text = self.generate_string(follow)
            self.append_text('"')
            return text
        raise DecodingError(f"unsupported type '{spec.type}'")
