"""Command-line entry point: ``uv run python -m src``."""

import argparse
import sys
from typing import List, Optional

from .io_utils import InputError, load_functions, load_prompts
from .pipeline import run_pipeline
from .vocabulary import VocabularyError

DEFAULT_FUNCTIONS = "data/input/functions_definition.json"
DEFAULT_INPUT = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT = "data/output/function_calling_results.json"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural-language prompts into function "
        "calls using constrained decoding.",
    )
    parser.add_argument(
        "--functions_definition",
        default=DEFAULT_FUNCTIONS,
        help=f"functions JSON file (default: {DEFAULT_FUNCTIONS})",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help=f"prompts JSON file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"result JSON file (default: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the program and return the process exit code."""
    args = parse_args(argv)
    try:
        functions = load_functions(args.functions_definition)
        prompts, _ = load_prompts(args.input)
    except InputError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    try:
        from llm_sdk import Small_LLM_Model
    except ImportError as err:
        print(
            f"Error: cannot import llm_sdk ({err}). Copy the provided "
            "llm_sdk package next to src/ and run 'uv sync'.",
            file=sys.stderr,
        )
        return 1
    try:
        model = Small_LLM_Model()
        run_pipeline(model, functions, prompts, args.output)
    except (InputError, VocabularyError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as err:  # noqa: BLE001 - last-resort guard
        print(
            f"Error: unexpected failure ({type(err).__name__}: {err})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
