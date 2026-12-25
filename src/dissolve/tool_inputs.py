"""What the tools share: reading their arguments, refusing them, and laying out a table."""

from __future__ import annotations

import inspect
import math
from functools import wraps
from typing import Any, Callable, Optional, Sequence

from .contracts import tool_error
from .thermodynamics import (
    _available_solvents,
    bind_query_solvent_scope,
    expand_polymer_identity,
    get_fitted_solvent_status,
    identify_known_solvent,
    parse_solvent_scope_token,
    resolve_polymer,
    resolve_solvent,
    solvent_scope_stamp,
    solvents_outside_active_scope,
)


class _InputError(ValueError):
    """A caller-visible validation failure with structured detail."""

    def __init__(self, code: str, message: str, **detail: Any) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail


def _answers_refusals(fn: Callable[..., str]) -> Callable[..., str]:
    """Turn an _InputError raised anywhere in a tool into that tool's refusal."""

    @wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> str:
        try:
            return fn(*args, **kwargs)
        except _InputError as error:
            return tool_error(fn.__name__, str(error), error_code=error.code, **error.detail)

    return wrapped


def _with_solvent_scope(fn: Callable[..., str]) -> Callable[..., str]:
    """Bind optional ``solvent_scope`` for one tool call. Does not swallow ``_InputError``."""

    @wraps(fn)
    def wrapped(*args: Any, solvent_scope: Any = None, **kwargs: Any) -> str:
        try:
            if solvent_scope is not None:
                parse_solvent_scope_token(solvent_scope)
        except ValueError:
            return tool_error(
                fn.__name__,
                "solvent_scope must be common or all.",
                error_code="invalid_solvent_scope",
                requested=solvent_scope,
            )
        with bind_query_solvent_scope(solvent_scope):
            return fn(*args, **kwargs)

    signature = inspect.signature(fn)
    if "solvent_scope" not in signature.parameters:
        extra = inspect.Parameter(
            "solvent_scope",
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation=Optional[str],
        )
        wrapped.__signature__ = signature.replace(
            parameters=(*signature.parameters.values(), extra),
        )
    return wrapped


def _require_solvents_in_scope(resolved: Sequence[str]) -> None:
    outside = solvents_outside_active_scope(list(resolved))
    if outside:
        raise _InputError(
            "solvent_not_in_scope", "Solvent(s) not in the active solvent scope: " + ", ".join(outside),
            solvents=outside,
            remedy=("These are outside the default screening set, not unknown. When the user named them, repeat this "
                    "call with solvent_scope='all'."),
            **solvent_scope_stamp(),
        )


def _polymer_ambiguity_detail(
    value: object, field: str,
) -> dict[str, Any] | None:
    """Describe a known family only when a scalar boundary needs one member."""
    supplied = str(value or "").strip()
    members = expand_polymer_identity(supplied)
    if len(members) <= 1:
        return None
    return {
        "supplied_polymer": supplied,
        "polymer_field": field,
        "polymer_members": list(members),
    }


def _require_point_polymer(value: object, field: str) -> None:
    """Refuse a family name where one polymer is needed."""
    detail = _polymer_ambiguity_detail(value, field)
    if detail is not None:
        raise _InputError("ambiguous_polymer", f"{field} names a polymer family; choose one member.", **detail)


def _polymer_ambiguity_error(
    tool: str, value: object, field: str,
) -> str | None:
    """Return the shared scalar-family refusal, or None for a point identity."""
    try:
        _require_point_polymer(value, field)
    except _InputError as error:
        return tool_error(tool, str(error), error_code=error.code, **error.detail)
    return None


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Render a compact deterministic table artifact, never conversational prose."""
    if not rows:
        return ""
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ])


def _unique_names(values: Sequence[str]) -> list[str]:
    result, seen = [], set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            result.append(text)
            seen.add(key)
    return result


def _grid_polymers(labels: Sequence[str]) -> tuple[list[str], list[str]]:
    """The stored-grid polymers these feed labels stand for, each once, and the labels that stand for none."""
    names: dict[str, None] = {}
    unsupported: list[str] = []
    for label in labels:
        members = expand_polymer_identity(label)
        if not members:
            unsupported.append(label)
        names.update(dict.fromkeys(members))
    return list(names), unsupported


def _solvent_resolution_detail(solvent_name: str) -> dict[str, Any]:
    """Describe one unresolved model identity without collapsing its cause."""
    identity = identify_known_solvent(solvent_name)
    model_status = get_fitted_solvent_status(solvent_name)
    identity_status = "not_found" if identity is None else "known_without_grid_values"
    return {
        "solvent_name": solvent_name,
        "solvent_identity_status": identity_status,
        "fitted_model_status": model_status,
        "known_solvent_identity": identity,
    }


def _unknown_solvents(solvent_names: Sequence[str]) -> _InputError:
    """The refusal for names that resolve to no catalog solvent, with what is known about each."""
    unsupported = list(dict.fromkeys(str(item) for item in solvent_names))
    details = [_solvent_resolution_detail(item) for item in unsupported]
    return _InputError(
        "unknown_solvents", "Unsupported solvent(s): " + ", ".join(unsupported),
        unsupported_solvents=unsupported,
        unsupported_solvent_details=details,
        **(details[0] if len(details) == 1 else {}),
        available_count=len(_available_solvents()),
    )


def _grid_solvents(labels: Sequence[str]) -> tuple[list[str], list[str]]:
    """The catalog solvents these labels name, each once, and the labels that name none."""
    keys: dict[str, None] = {}
    unsupported: list[str] = []
    for label in labels:
        resolved = resolve_solvent(label)
        if resolved is None:
            unsupported.append(label)
        else:
            keys[resolved] = None
    return list(keys), unsupported


def _finite_optional(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise _InputError(
            f"invalid_{field}", f"{field} must be a finite number or null.",
            field=field, supplied_value=value,
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise _InputError(
            f"invalid_{field}", f"{field} must be a finite number or null.",
            field=field, supplied_value=value,
        ) from error
    if not math.isfinite(number):
        raise _InputError(
            f"non_finite_{field}", f"{field} must be finite.",
            field=field, supplied_value=value,
        )
    return number


def _page_integer(value: object, field: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise _InputError(
            f"invalid_{field}", f"{field} must be a {qualifier} integer.",
            field=field, supplied_value=value,
        )
    return value


def _top_k(value: int) -> int:
    try:
        return max(1, min(int(value), 50))
    except (TypeError, ValueError):
        return 10


def _retained_limit(value: object) -> float | None:
    """max_retained_pct as a number; None leaves the limit off."""
    if value is None:
        return None
    try:
        limit = float(value)
    except (TypeError, ValueError):
        limit = math.nan
    if not math.isfinite(limit) or limit < 0:
        raise _InputError("invalid_max_retained_pct", "max_retained_pct must be a finite wt% of at least 0.")
    return limit


def _temperature_scope(minimum_supplied: bool, maximum_supplied: bool) -> str:
    """Which temperature bounds the caller gave."""
    if minimum_supplied:
        return "user_bounded" if maximum_supplied else "user_min_to_grid_max"
    return "grid_min_to_user_max" if maximum_supplied else "full_stored_grid_domain"


def normalize_feed_composition(
    supplied: Optional[dict[str, float]], polymers: list[str],
) -> Optional[dict[str, float]]:
    if supplied is None:
        return None
    if not isinstance(supplied, dict) or not supplied:
        raise _InputError(
            "invalid_feed_composition", "feed_mass_fractions must map every feed polymer to a fraction or percent",
        )
    resolved: dict[str, float] = {}
    for name, raw in supplied.items():
        supplied_polymer = str(name).strip()
        _require_point_polymer(supplied_polymer, "feed_mass_fractions")
        members = expand_polymer_identity(supplied_polymer)
        polymer = members[0] if members else resolve_polymer(supplied_polymer)
        try:
            value = float(raw)
        except (TypeError, ValueError) as error:
            raise _InputError("invalid_feed_composition", str(error)) from None
        if polymer is None or not math.isfinite(value) or value <= 0:
            raise _InputError(
                "invalid_feed_composition", "feed_mass_fractions contains an unknown polymer or invalid value",
            )
        resolved[polymer] = resolved.get(polymer, 0.0) + value
    if set(resolved) != set(polymers):
        raise _InputError(
            "invalid_feed_composition", "feed_mass_fractions must cover exactly the screened feed polymers",
        )
    total = sum(resolved.values())
    if abs(total - 100.0) <= 0.01:
        resolved = {key: value / 100.0 for key, value in resolved.items()}
    elif abs(total - 1.0) > 0.0001:
        raise _InputError("invalid_feed_composition", "feed_mass_fractions must sum to 1 or 100")
    return resolved


def _feed_names(values: object) -> tuple[list[str], list[str]]:
    if not isinstance(values, (list, tuple)):
        return [], ["feed_polymers must be a list"]
    names, unsupported = _grid_polymers([str(value).strip() for value in values])
    return names, list(dict.fromkeys(unsupported))
