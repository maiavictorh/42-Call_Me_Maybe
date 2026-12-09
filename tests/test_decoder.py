"""Tests for the constrained decoder using a fake model."""

import json
from pathlib import Path
from typing import List, Optional

from src.decoder import ConstrainedDecoder
from src.models import FunctionDefinition
from src.pipeline import build_prompt, run_pipeline
from src.models import PromptItem
from src.vocabulary import Vocabulary, feed_string

from .fake_model import FakeModel

FUNCS: List[FunctionDefinition] = [
    FunctionDefinition.model_validate(f)
    for f in [
        {
            "name": "fn_add_numbers",
            "description": "Add two numbers.",
            "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
            "returns": {"type": "number"},
        },
        {
            "name": "fn_greet",
            "description": "Greet.",
            "parameters": {"name": {"type": "string"}},
        },
        {
            "name": "fn_flag",
            "description": "Flag.",
            "parameters": {
                "on": {"type": "boolean"},
                "n": {"type": "integer"},
            },
        },
        {"name": "fn_greet_all", "description": "x", "parameters": {}},
    ]
]


def _decoder(
    tmp_path: Path, target: Optional[str], seed: int = 0
) -> ConstrainedDecoder:
    model = FakeModel(str(tmp_path), target, seed)
    return ConstrainedDecoder(model, Vocabulary(model.path))


def test_scripted_numbers(tmp_path: Path) -> None:
    """An ideal model gets the right function and numbers."""
    target = '{"name": "fn_add_numbers", "parameters": {"a": 12, "b": 3.5}}'
    dec = _decoder(tmp_path, target)
    dec.reset("hi")
    call = dec.generate_call(FUNCS)
    assert call == {
        "name": "fn_add_numbers",
        "parameters": {"a": 12.0, "b": 3.5},
    }


def test_scripted_string_with_escape(tmp_path: Path) -> None:
    """Strings may contain escapes and end where the model wants."""
    target = '{"name": "fn_greet", "parameters": {"name": "hello \\\\d"}}'
    dec = _decoder(tmp_path, target)
    dec.reset("hi")
    call = dec.generate_call(FUNCS)
    assert call["name"] == "fn_greet"
    assert call["parameters"] == {"name": "hello \\d"}


def test_prefix_function_names(tmp_path: Path) -> None:
    """fn_greet is a prefix of fn_greet_all: both must be reachable."""
    dec = _decoder(tmp_path, '{"name": "fn_greet_all", "parameters": {}}')
    dec.reset("hi")
    assert dec.generate_call(FUNCS)["name"] == "fn_greet_all"
    dec = _decoder(tmp_path, '{"name": "fn_greet", "parameters": {"name": "a"}}')  # noqa: E501
    dec.reset("hi")
    assert dec.generate_call(FUNCS)["name"] == "fn_greet"


def test_random_logits_always_valid(tmp_path: Path) -> None:
    """Whatever the model wants, the output obeys the schema."""
    for seed in range(25):
        dec = _decoder(tmp_path, None, seed)
        dec.reset("anything")
        call = dec.generate_call(FUNCS)
        func = next(f for f in FUNCS if f.name == call["name"])
        assert list(call["parameters"]) == list(func.parameters)
        for key, spec in func.parameters.items():
            value = call["parameters"][key]
            kinds = {
                "number": float,
                "integer": int,
                "string": str,
                "boolean": bool,
            }
            assert isinstance(value, kinds[spec.type])
        json.dumps(call)


def test_pipeline_writes_valid_file(tmp_path: Path) -> None:
    """The pipeline writes a JSON array with exactly the 3 keys."""
    model = FakeModel(str(tmp_path), None, 3)
    out = tmp_path / "out" / "res.json"
    run_pipeline(
        model, FUNCS, [PromptItem(prompt="a"), PromptItem(prompt="b")],
        str(out), verbose=False,
    )
    data = json.loads(out.read_text())
    assert len(data) == 2
    assert all(set(d) == {"prompt", "name", "parameters"} for d in data)


def test_feed_string_rules() -> None:
    """The JSON string state machine accepts and rejects correctly."""
    assert feed_string(False, "abc") is False
    assert feed_string(False, "\\") is True
    assert feed_string(True, "n") is False
    assert feed_string(True, "d") is None
    assert feed_string(False, '"') is None
    assert feed_string(False, "\n") is None


def test_build_prompt_lists_functions() -> None:
    """The prompt mentions every function and the request."""
    text = build_prompt("do it", FUNCS)
    assert "fn_greet" in text and "do it" in text
