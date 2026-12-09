*This project has been created as part of the 42 curriculum by <your_login>.*

# call me maybe

## Description

Large language models answer in prose; programs need structured calls.
This project turns a natural-language request such as
`"What is the sum of 40 and 2?"` into a function call:

```json
{"prompt": "What is the sum of 40 and 2?", "name": "fn_add_numbers",
 "parameters": {"a": 40.0, "b": 2.0}}
```

It uses the small `Qwen/Qwen3-0.6B` model through the provided `llm_sdk`
and **constrained decoding**, so the output is valid, schema-compliant JSON
by construction instead of by luck. The function is always chosen by the
LLM; no keyword heuristics are used.

## Instructions

```bash
make install        # uv sync
make run            # uv run python -m src
make debug          # run under pdb
make lint           # flake8 + mypy
make lint-strict    # flake8 + mypy --strict
make test           # pytest (uses a fake model, no download needed)
make clean
```

Custom paths:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

Defaults: inputs in `data/input/`, result in
`data/output/function_calling_results.json`. Requirements: Python 3.10+,
`uv`, and the official `llm_sdk/` folder next to `src/`.

## Algorithm explanation

Generation is greedy and token by token. For each prompt the decoder keeps
a list of token ids and alternates between two modes:

1. **Forced structure.** Text whose content is known (`{"name": "`, keys,
   `, `, `}}`) is tokenized with `encode` and appended without calling the
   model.
2. **Decision points.** The model is asked for logits. Every token that
   would break the grammar gets logit `-inf` (it is simply excluded from
   the arg-max) and the best remaining token is appended.

Decision points by type:

- **Function name**: only tokens that keep the text a prefix of one defined
  name. Candidate tokens are found by looking up every prefix of the
  remaining name text in a text->id table built from the vocabulary file.
  If one name is a prefix of another, a token starting with `"` may end the
  shorter name.
- **number / integer**: only digit, `-` and `.` tokens that keep the text a
  valid number prefix (regex). The model ends the number by preferring a
  token that starts with the structural character that must follow (`,` or
  `}`), allowed only when the number is complete.
- **string**: any token without a raw `"`, control character or invalid
  backslash escape (a pre-computed boolean mask over the vocabulary). The
  string ends when the model prefers a token starting with `"` (optionally
  followed by `,`/`}`). Escapes such as `\\` and `\n` are tracked by a small
  state machine, and the raw text is decoded with `json.loads`.
- **boolean / null / enum**: same literal-prefix mechanism as names.

The vocabulary file stores byte-level BPE tokens (`Ġ` = space, etc.), so
tokens are converted back to bytes/UTF-8 with the GPT-2 byte alphabet.
Tokens that are only a fragment of a multi-byte character are excluded.
The prompt is a Qwen ChatML prompt with thinking disabled that lists the
functions; the JSON skeleton is then forced.

## Design decisions

- **Pydantic** models validate input files and the output entries.
- **Skeleton forcing** shrinks the search space: the model only decides
  what is genuinely open, which also saves forward passes. If only one
  token is valid, it is taken without calling the model.
- **Numbers are returned as floats** for `number` (`2.0`, as in the
  subject's example) and ints for `integer`.
- **Graceful failures**: missing/invalid files give a clear message and
  exit code 1; invalid prompt entries and failed prompts are skipped with a
  warning; length caps (24 chars per number, 160 tokens per string) stop
  runaway generation.
- Only public `llm_sdk` methods are used (`get_logits_from_input_ids`,
  `get_path_to_vocab_file`, `encode`). No `transformers`, `torch` or
  `outlines` is imported in `src/`.
- Supported parameter types: `number`, `integer`, `string`, `boolean`,
  `null`, plus `enum`. Other types are rejected with a clear error.

## Performance analysis

- **Validity**: 100% by construction; unit tests with random logits (25
  seeds) always produce schema-correct calls.
- **Speed**: one forward pass per decision token, none for forced text.
  A call typically needs roughly 10-30 forward passes. Fill in your own
  timing for the full test file here after running on your machine:
  `<measured seconds>`.
- **Accuracy**: depends on the model's choices at the decision points.
  Fill in the share of correct names/arguments you measured on your test
  set here: `<measured %>`.

## Challenges faced

- Byte-level vocabulary: tokens are not plain text, so a byte->unicode
  decoder was needed to compare them with JSON syntax.
- Ending values: numbers and strings have no fixed length, so "stop" is
  modelled as the model choosing the token that starts the following
  structural text.
- Function names that are prefixes of other names.
- Masking about 150k tokens per step quickly: the string mask is
  pre-computed with numpy; only backslash tokens are checked per state.

## Testing strategy

`tests/` runs offline with a fake byte-level model: scripted logits check
that a well-behaved model gets exact results (numbers, escapes, prefix
names), random logits check that the output is always valid, and I/O tests
check missing files, broken JSON, unsupported types and CLI exit codes.
Run `make test`. Also run the program on your own prompts, including empty
strings, large numbers, special characters and ambiguous requests.

## Example usage

```bash
$ make run
[1/10] fn_add_numbers({'a': 2.0, 'b': 3.0})
...
$ head data/output/function_calling_results.json
```

## Resources

- Qwen3 model card and tokenizer docs (Hugging Face).
- Byte-pair encoding: Sennrich et al., *Neural Machine Translation of Rare
  Words with Subword Units*.
- Willard & Louf, *Efficient Guided Generation for LLMs* (constrained
  decoding with finite-state machines).
- JSON specification (RFC 8259).

**Use of AI**: was used to draft the code structure,
the test suite and this README. All of it was reviewed, run and must be
understood and defended by the author; the constrained-decoding design was
checked against the subject's rules.
