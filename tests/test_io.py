"""Tests for input loading and error handling."""

import json
from pathlib import Path

import pytest

from src.__main__ import main
from src.io_utils import InputError, load_functions, load_prompts


def test_missing_file(tmp_path: Path) -> None:
    """A missing file gives a clear InputError."""
    with pytest.raises(InputError):
        load_functions(str(tmp_path / "nope.json"))


def test_invalid_json(tmp_path: Path) -> None:
    """Broken JSON gives a clear InputError."""
    bad = tmp_path / "bad.json"
    bad.write_text("[{,}")
    with pytest.raises(InputError):
        load_prompts(str(bad))


def test_unsupported_type(tmp_path: Path) -> None:
    """Unknown parameter types are rejected up front."""
    path = tmp_path / "f.json"
    path.write_text(json.dumps(
        [{"name": "f", "parameters": {"x": {"type": "array"}}}]
    ))
    with pytest.raises(InputError):
        load_functions(str(path))


def test_bad_prompt_entries_skipped(tmp_path: Path) -> None:
    """Malformed prompt entries are skipped, valid ones kept."""
    path = tmp_path / "p.json"
    path.write_text(json.dumps([{"prompt": "ok"}, {"x": 1}, 5]))
    prompts, skipped = load_prompts(str(path))
    assert len(prompts) == 1 and skipped == 2


def test_cli_missing_inputs_returns_error(tmp_path: Path) -> None:
    """The CLI exits with code 1 instead of crashing."""
    code = main(["--input", str(tmp_path / "x.json"),
                 "--functions_definition", str(tmp_path / "y.json")])
    assert code == 1
