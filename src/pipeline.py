"""End-to-end pipeline: prompts in, validated function calls out."""

import sys
from typing import List, Sequence

from .decoder import ConstrainedDecoder, DecodingError, LanguageModel
from .io_utils import write_results
from .models import FunctionCallResult, FunctionDefinition, PromptItem
from .vocabulary import Vocabulary

SYSTEM_PROMPT = (
    "You are a function-calling engine. Read the user's request, pick the "
    "single function that solves it and extract its arguments.\n"
    "Rules:\n"
    "- Reply only with JSON: {\"name\": <function>, \"parameters\": "
    "{<argument>: <value>}}.\n"
    "- Copy argument values exactly as they appear in the request.\n"
    "- Numbers are plain numbers, strings are the literal text asked for.\n"
    "- Do not answer the request yourself.\n\n"
    "Available functions:\n{functions}"
)


def describe_function(function: FunctionDefinition) -> str:
    """Return a one-line description of a function for the prompt."""
    args = ", ".join(
        f"{name}: {spec.type}" for name, spec in function.parameters.items()
    )
    return (
        f"- {function.name}({args}) -> {function.returns.type}: "
        f"{function.description}"
    )


def build_prompt(
    request: str, functions: Sequence[FunctionDefinition]
) -> str:
    """Build the chat prompt (Qwen ChatML, thinking disabled).

    Args:
        request: The user's natural-language request.
        functions: Functions the model may call.

    Returns:
        The text that precedes the generated JSON.
    """
    listing = "\n".join(describe_function(f) for f in functions)
    system = SYSTEM_PROMPT.replace("{functions}", listing)
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def run_pipeline(
    model: LanguageModel,
    functions: Sequence[FunctionDefinition],
    prompts: Sequence[PromptItem],
    output_path: str,
    verbose: bool = True,
) -> List[FunctionCallResult]:
    """Translate every prompt into a function call and save the results.

    A prompt that fails is reported and skipped; it never stops the run.

    Args:
        model: Language model (logits + encoder + vocabulary path).
        functions: Available function definitions.
        prompts: Requests to translate.
        output_path: Where to write the JSON result file.
        verbose: Print one progress line per prompt.

    Returns:
        The successfully generated results.
    """
    vocab = Vocabulary(model.get_path_to_vocab_file())
    decoder = ConstrainedDecoder(model, vocab)
    results: List[FunctionCallResult] = []
    for index, item in enumerate(prompts, start=1):
        try:
            decoder.reset(build_prompt(item.prompt, functions))
            call = decoder.generate_call(functions)
            result = FunctionCallResult(
                prompt=item.prompt,
                name=call["name"],
                parameters=call["parameters"],
            )
        except (DecodingError, ValueError, RuntimeError, IndexError) as err:
            print(
                f"Warning: prompt #{index} failed ({err}); skipped.",
                file=sys.stderr,
            )
            continue
        results.append(result)
        if verbose:
            print(
                f"[{index}/{len(prompts)}] {result.name}"
                f"({result.parameters})"
            )
    write_results(output_path, results)
    return results
