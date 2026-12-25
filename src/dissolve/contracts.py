"""Strict, bounded JSON contracts shared by DISSOLVE tools and the harness."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from json.encoder import encode_basestring
from numbers import Integral, Real
from typing import Any


def normalize_json(value: Any) -> Any:
    """Recursively coerce values to strict JSON primitives; non-finite is null."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, Mapping):
        return {str(key): normalize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [normalize_json(item) for item in value]
    raise TypeError(f"Unsupported tool-result value: {type(value).__name__}")


_SCALAR_TEXT = {
    str: encode_basestring,
    int: int.__repr__,
    float: lambda value: float.__repr__(value) if math.isfinite(value) else "null",
    bool: lambda value: "true" if value else "false",
    type(None): lambda value: "null",
}
_TEXT_KEYS = frozenset({str})


def indented_json(value: Any, newline: str = "\n") -> str:
    """The text of json.dumps(normalize_json(value), ensure_ascii=False, indent=2), in one pass and about three times
    faster: with an indent the standard library leaves its C encoder for nested generators."""
    kind = type(value)
    if kind in _SCALAR_TEXT:
        return _SCALAR_TEXT[kind](value)
    inner = newline + "  "
    if kind is dict and _TEXT_KEYS.issuperset(map(type, value)):
        parts = [f"{encode_basestring(key)}: {_SCALAR_TEXT[type(item)](item)}" if type(item) in _SCALAR_TEXT
                 else f"{encode_basestring(key)}: {indented_json(item, inner)}" for key, item in value.items()]
        return f"{{{inner}{(',' + inner).join(parts)}{newline}}}" if parts else "{}"
    if kind is list or kind is tuple:
        parts = [_SCALAR_TEXT[type(item)](item) if type(item) in _SCALAR_TEXT else indented_json(item, inner)
                 for item in value]
        return f"[{inner}{(',' + inner).join(parts)}{newline}]" if parts else "[]"
    plain = normalize_json(value)  # numpy numbers, enumerations, sets, mappings with other keys
    return indented_json(plain, newline) if type(plain) in (dict, list) else json.dumps(plain, ensure_ascii=False)


def tool_result(
    tool: str,
    *,
    success: bool,
    display: str = "",
    **data: Any,
) -> str:
    """Serialize the stable v11 tool envelope without NaN or Infinity."""
    payload = {"tool_name": tool, "success": success, **data}
    return indented_json({"display": display, "data": payload})


def tool_success(tool: str, *, display: str = "", **data: Any) -> str:
    return tool_result(tool, success=True, display=display, **data)


def tool_error(
    tool: str,
    message: str,
    *,
    error_code: str = "invalid_input",
    **data: Any,
) -> str:
    return tool_result(
        tool,
        success=False,
        display=message,
        error=message,
        error_code=error_code,
        **data,
    )


def parse_tool_result(value: str) -> dict[str, Any]:
    parsed = json.loads(value)
    if set(parsed) != {"display", "data"} or not isinstance(parsed["data"], dict):
        raise ValueError("Invalid DISSOLVE tool envelope")
    return parsed
