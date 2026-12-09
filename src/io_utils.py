"""Reading the input files and writing the result file safely."""

import json
import os
import sys
from typing import Any, List, Tuple

from pydantic import ValidationError

from .models import FunctionCallResult, FunctionDefinition, PromptItem


class InputError(Exception):
    """Raised for missing, unreadable or malformed input files."""


def _read_json(path: str) -> Any:
    """Parse a JSON file, converting every failure into InputError."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as err:
        raise InputError(f"file not found: '{path}'") from err
    except IsADirectoryError as err:
        raise InputError(f"'{path}' is a directory, not a file") from err
    except PermissionError as err:
        raise InputError(f"permission denied: '{path}'") from err
    except json.JSONDecodeError as err:
        raise InputError(f"invalid JSON in '{path}': {err}") from err
    except (OSError, UnicodeDecodeError) as err:
        raise InputError(f"cannot read '{path}': {err}") from err


def load_functions(path: str) -> List[FunctionDefinition]:
    """Load and validate the function definitions.

    Args:
        path: Path of functions_definition.json.

    Returns:
        The validated list of functions (never empty).

    Raises:
        InputError: If the file is unusable or a definition is invalid.
    """
    data = _read_json(path)
    if not isinstance(data, list):
        raise InputError(f"'{path}' must contain a JSON array of functions")
    functions: List[FunctionDefinition] = []
    for index, item in enumerate(data):
        try:
            functions.append(FunctionDefinition.model_validate(item))
        except ValidationError as err:
            raise InputError(
                f"invalid function #{index} in '{path}': "
                f"{_short(err)}"
            ) from err
    if not functions:
        raise InputError(f"'{path}' does not define any function")
    names = [f.name for f in functions]
    if len(set(names)) != len(names):
        raise InputError(f"duplicate function names in '{path}'")
    return functions


def load_prompts(path: str) -> Tuple[List[PromptItem], int]:
    """Load the natural-language prompts.

    Invalid entries are skipped (with a warning) instead of aborting.

    Args:
        path: Path of function_calling_tests.json.

    Returns:
        The valid prompts and the number of skipped entries.

    Raises:
        InputError: If the file itself is unusable.
    """
    data = _read_json(path)
    if not isinstance(data, list):
        raise InputError(f"'{path}' must contain a JSON array of prompts")
    prompts: List[PromptItem] = []
    skipped = 0
    for index, item in enumerate(data):
        try:
            prompts.append(PromptItem.model_validate(item))
        except ValidationError as err:
            skipped += 1
            print(
                f"Warning: skipping entry #{index} of '{path}': "
                f"{_short(err)}",
                file=sys.stderr,
            )
    return prompts, skipped


def write_results(path: str, results: List[FunctionCallResult]) -> None:
    """Write the results as a JSON array, creating folders if needed.

    Args:
        path: Destination file.
        results: Entries to serialize.

    Raises:
        InputError: If the file cannot be written.
    """
    try:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                [r.model_dump() for r in results],
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")
    except OSError as err:
        raise InputError(f"cannot write '{path}': {err}") from err


def _short(err: ValidationError) -> str:
    """Return a one-line summary of a pydantic validation error."""
    first = err.errors()[0]
    where = ".".join(str(p) for p in first["loc"])
    return f"{where}: {first['msg']}" if where else str(first["msg"])
