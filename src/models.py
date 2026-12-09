"""Pydantic models describing the inputs and outputs of the project."""

from typing import Any, Dict, Optional

from pydantic import BaseModel, field_validator

SUPPORTED_TYPES = ("number", "integer", "string", "boolean", "null")


class ParameterSpec(BaseModel):
    """Type description of a single function parameter or return value.

    Attributes:
        type: JSON-schema style type name (number, integer, string, ...).
        enum: Optional closed list of allowed values.
    """

    type: str
    enum: Optional[list[Any]] = None

    @field_validator("type")
    @classmethod
    def _check_type(cls, value: str) -> str:
        """Reject types the constrained decoder cannot generate."""
        if value not in SUPPORTED_TYPES:
            raise ValueError(
                f"unsupported type '{value}' "
                f"(supported: {', '.join(SUPPORTED_TYPES)})"
            )
        return value


class ReturnSpec(BaseModel):
    """Return type of a function (informational only)."""

    type: str = "string"


class FunctionDefinition(BaseModel):
    """One callable function as declared in functions_definition.json."""

    name: str
    description: str = ""
    parameters: Dict[str, ParameterSpec] = {}
    returns: ReturnSpec = ReturnSpec()


class PromptItem(BaseModel):
    """One natural-language request from function_calling_tests.json."""

    prompt: str


class FunctionCallResult(BaseModel):
    """One entry of the output file."""

    prompt: str
    name: str
    parameters: Dict[str, Any]
