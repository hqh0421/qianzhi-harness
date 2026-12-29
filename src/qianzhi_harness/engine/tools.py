"""Host-owned tool boundary.

The model supplies JSON arguments only. The host supplies implementation,
schema, and ToolScope separately; a provider's call ID is a correlation ID,
not an authenticated principal. The default path validates and normalizes
arguments before any handler is called.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from qianzhi_harness.dispatch import _mask_dispatch
from qianzhi_harness.engine.messages import ToolMessage
from qianzhi_harness.engine.middleware import ToolScope
from qianzhi_harness.engine.streaming import check_stream_abort

__all__ = ["HostTool"]

ToolCoroutine = Callable[[dict[str, Any], ToolScope], Awaitable[Any]]
ArgumentValidator = Callable[[dict[str, Any]], dict[str, Any]]

# The provider parser uses this sentinel for malformed JSON. Never expose it as
# a normal handler input, even in the explicit host self-validation mode.
_RESERVED = "_raw"


def _json_value(value: Any) -> bool:
    if type(value) in (str, int, bool, type(None)):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_json_value(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _json_value(item) for key, item in value.items())
    return False


def _object_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Close all named object fields in generated metadata; maps stay maps."""
    def close(value: Any) -> Any:
        if isinstance(value, list):
            return [close(item) for item in value]
        if not isinstance(value, dict):
            return value
        copied = {key: close(item) for key, item in value.items()}
        if copied.get("type") == "object" and "properties" in copied:
            copied["additionalProperties"] = False
        return copied

    return close(schema)


def _resolve_schema(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    ref = schema.get("$ref")
    if not isinstance(ref, str):
        return schema
    if not ref.startswith("#/$defs/"):
        raise ValueError("unsupported generated schema reference")
    return {**root["$defs"][ref.removeprefix("#/$defs/")], **{
        key: value for key, value in schema.items() if key != "$ref"
    }}


def _matches_shape(value: Any, schema: dict[str, Any], root: dict[str, Any]) -> bool:
    schema = _resolve_schema(schema, root)
    type_name = schema.get("type")
    if type_name == "object" and not isinstance(value, dict):
        return False
    if type_name == "array" and not isinstance(value, list):
        return False
    if type_name in ("null", "boolean", "string", "integer", "number") and isinstance(value, (dict, list)):
        return False
    if "const" in schema and value != schema["const"]:
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if isinstance(value, dict):
        if any(key not in value for key in schema.get("required", ())):
            return False
        for key, prop in schema.get("properties", {}).items():
            if key in value and not _matches_shape(value[key], prop, root):
                return False
    return True


def _reject_extra(value: Any, schema: dict[str, Any], root: dict[str, Any]) -> None:
    """Compatibility guard for Pydantic 2.9-2.11 and pre-normalization inputs.

    Pydantic's runtime extra=forbid override is unavailable in older supported
    releases. Check generated named object schemas recursively, including
    nested typed dicts and reference definitions. Ambiguous alternative object
    shapes fail closed if a candidate would discard fields. Explicitly
    discriminated alternatives and intentional dict-valued maps are supported.
    Pydantic remains the actual type/constraint validator.
    """
    schema = _resolve_schema(schema, root)
    for keyword in ("anyOf", "oneOf"):
        alternatives = schema.get(keyword)
        if alternatives and isinstance(value, (dict, list)):
            candidates = [branch for branch in alternatives if _matches_shape(value, branch, root)]
            if not candidates:
                raise ValueError("no matching object or array alternative")
            for branch in candidates:
                _reject_extra(value, branch, root)
    for branch in schema.get("allOf", ()):
        _reject_extra(value, branch, root)
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties")
        for key, item in value.items():
            if key in properties:
                _reject_extra(item, properties[key], root)
            elif "properties" in schema or additional is False:
                raise ValueError("unknown field")
            elif isinstance(additional, dict):
                _reject_extra(item, additional, root)
    elif isinstance(value, list):
        prefix = schema.get("prefixItems", ())
        for index, item in enumerate(value):
            child = prefix[index] if index < len(prefix) else schema.get("items")
            if isinstance(child, dict):
                _reject_extra(item, child, root)


# Introduced after Pydantic 2.9. The compatibility guard above supplies the
# same unknown-field boundary for ordinary generated object schemas there.
_HAS_EXTRA_OVERRIDE = "extra" in inspect.signature(BaseModel.model_validate).parameters


@dataclass(frozen=True)
class HostTool:
    """A host-owned tool.

    By default the Pydantic schema is authoritative; only its normalized dump
    is sent to the handler. With no schema, only an empty object is accepted.
    `model_schema_override` is provider presentation metadata, never a
    runtime authorization policy. For non-Pydantic schemas, explicitly set
    `auto_validate=False` and provide a trusted argument_validator. Existing
    self-validating host handlers may omit that validator, but then the
    handler is responsible for validating all arguments before side effects.
    This old escape hatch is unsafe for untrusted implementations.

    Host extensions belong in the host closure or ToolScope, not model args.
    Timeout limits waiting for cooperative async handlers, not rollback or
    exactly-once execution. A host must reconcile uncertain side effects.
    """

    name: str
    description: str = ""
    args_schema: type[BaseModel] | None = None
    coroutine: ToolCoroutine | None = None
    model_schema_override: dict[str, Any] | None = None
    timeout_s: float | None = None
    auto_validate: bool = True
    argument_validator: ArgumentValidator | None = None

    @_mask_dispatch()
    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("HostTool requires a non-empty name")
        if self.args_schema is not None and (
            not isinstance(self.args_schema, type) or not issubclass(self.args_schema, BaseModel)
        ):
            raise TypeError("args_schema must be a Pydantic BaseModel class")
        if self.timeout_s is not None and (
            type(self.timeout_s) not in (int, float) or not math.isfinite(self.timeout_s) or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a finite positive number or None")
        if self.argument_validator is not None and not callable(self.argument_validator):
            raise TypeError("argument_validator must be callable")
        if self.model_schema_override is not None:
            if not isinstance(self.model_schema_override, dict):
                raise TypeError("model_schema_override must be a dictionary")
            object.__setattr__(self, "model_schema_override", deepcopy(self.model_schema_override))
        # Ensure ordinary data-object schema; root scalar models cannot be
        # represented safely as function keyword arguments.
        if self.auto_validate and self.args_schema is not None:
            schema = _object_schema(self.args_schema.model_json_schema())
            resolved = _resolve_schema(schema, schema)
            if resolved.get("type") != "object":
                raise TypeError("tool arguments must use an object schema")
            if _RESERVED in resolved.get("properties", {}):
                raise ValueError(f"{_RESERVED!r} is reserved for JSON parse errors")

    @property
    @_mask_dispatch()
    def tool_call_schema(self) -> dict[str, Any]:
        """Provider metadata; return a fresh copy for each call."""
        if self.model_schema_override is not None:
            return {**deepcopy(self.model_schema_override), "description": self.description}
        if self.args_schema is None:
            return {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
                "description": self.description,
            }
        schema = self.args_schema.model_json_schema()
        if self.auto_validate:
            schema = _object_schema(schema)
        return {**schema, "description": self.description}

    def _error(self, scope: ToolScope, content: str) -> ToolMessage:
        return ToolMessage(content=content, tool_call_id=scope.tool_call_id, name=self.name, status="error")

    @_mask_dispatch()
    def _prepare_arguments(self, arguments: dict[str, Any], *, scope: ToolScope) -> dict[str, Any] | ToolMessage:
        """Validate and normalize once, without dispatching the handler."""
        if self.coroutine is None:
            raise ValueError(f"Tool {self.name!r} has no implementation")
        try:
            if not isinstance(arguments, dict) or not _json_value(arguments):
                raise ValueError("arguments must be a JSON object")
        except (ValueError, RecursionError):
            return self._error(scope, f"Tool argument validation error for {self.name}: expected a JSON object.")
        if _RESERVED in arguments:
            return self._error(scope, f"Tool argument JSON parse error for {self.name}: invalid JSON. Retry with valid JSON object.")
        call_args = deepcopy(arguments)
        try:
            if self.auto_validate:
                if self.args_schema is None:
                    if call_args:
                        raise ValueError("tool accepts no arguments")
                else:
                    schema = _object_schema(self.args_schema.model_json_schema())
                    _reject_extra(call_args, schema, schema)
                    if _HAS_EXTRA_OVERRIDE:
                        parsed = self.args_schema.model_validate(call_args, extra="forbid")
                    else:
                        parsed = self.args_schema.model_validate(call_args)
                    # model_dump uses canonical Python names and types. Do not
                    # merge raw arguments back into this validated dictionary.
                    call_args = parsed.model_dump(exclude=set(type(parsed).model_computed_fields))
            if self.argument_validator is not None:
                call_args = self.argument_validator(call_args)
                if not isinstance(call_args, dict) or not _json_value(call_args) or _RESERVED in call_args:
                    raise ValueError("validator must return a JSON object without reserved fields")
        except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
            # Avoid echoing private input values or schema/validator exceptions
            # into model messages, logs or persisted conversation snapshots.
            return self._error(scope, f"Tool argument validation error for {self.name}. Correct the arguments and retry.")
        except Exception:  # noqa: BLE001 - fail closed on trusted validator faults
            # A custom trusted validation adapter failed unexpectedly. Do not
            # continue to the side-effecting handler.
            return self._error(scope, f"Tool argument validation error for {self.name}: validator failed.")

        return call_args

    async def ainvoke(self, arguments: dict[str, Any], *, scope: ToolScope) -> Any:
        prepared = self._prepare_arguments(arguments, scope=scope)
        if isinstance(prepared, ToolMessage):
            return prepared
        return await self._invoke_prepared(prepared, scope=scope)

    async def _invoke_prepared(self, call_args: dict[str, Any], *, scope: ToolScope) -> Any:
        # Only used internally after the exact same validation path; the
        # handler still owns dynamic authorization, approval and side effects.
        if self.coroutine is None:
            raise ValueError(f"Tool {self.name!r} has no implementation")
        async def dispatch():
            # Preflight/validation or a scheduled timeout task can introduce
            # a gap after the loop's dispatch admission check.
            with _mask_dispatch():
                check_stream_abort()
                return await self.coroutine(call_args, scope)

        if self.timeout_s is not None:
            try:
                return await asyncio.wait_for(dispatch(), timeout=self.timeout_s)
            except TimeoutError:
                return self._error(
                    scope,
                    f"Tool {self.name} timed out after {self.timeout_s}s. Side-effect outcome may be unknown.",
                )
        return await dispatch()
