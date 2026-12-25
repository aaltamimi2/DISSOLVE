"""What the model sees of a tool result: whole when small, else a handle with a first page that result_read continues."""

from __future__ import annotations

import json
from typing import Any

from dissolve import contaminants
from dissolve.session import current_tool_session, handle_rows, load_handle, primary_row_key, store_handle

_PROCESS_ECONOMICS_HANDLE_TOOLS = frozenset({
    "evaluate_process",
    "rank_landscape",
})
_ALWAYS_HANDLE_TOOLS = _PROCESS_ECONOMICS_HANDLE_TOOLS | frozenset({
    "plan_multistage_separation",
    "calculate",  # a column of results is always addressable, so the next calculation can take it by handle
})
# Record lists a paged result keeps in the model's view; every other one waits for result_read. A family screen's
# coverage (how many members it screened, how many the release lacks and why) went missing from the answer, and so
# did a safety ranking's order, ties and missing scores once the comparison grew past one page.
_COMPACT_KEEP_LISTS = frozenset({"ranked_path_index", "stage1_shortlists", "family_coverage", "ranking"})
_PAGE, _BYTE, _LIM = 20, 8192, 50
# The most one page of rows may put in the model's context. A contaminant class screened in every solvent
# nests 26 records in each row, which made a 20-row first page 250 KB and ended the turn at compaction.
_PAGE_BYTES = 24576


def _refuse(refusal: str, **extra: Any) -> dict[str, Any]:
    return {"available": False, "refusal": refusal, **extra}


def _is_rows(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, dict) for item in value)


def _rows_that_fit(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Whole rows, as many as fit _PAGE_BYTES, and never fewer than one."""
    used = 0
    for n, row in enumerate(rows):
        used += len(json.dumps(row)) + 2
        if n and used > _PAGE_BYTES:
            return rows[:n]
    return rows


# Log10 partition fields as the model sees them. Past ±6 a substance is effectively all in one phase, so the model
# gets the bound, not the number (owner, 2026-09-24). Engines that compare logD call the tools directly and keep it.
_BOUNDED_LOG_KEYS = frozenset({
    "logd", "tabulated_logd", "computed_delta_logd", "contaminant_logd_min", "logp_solvent_over_polymer",
})


def _bound_logs(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: contaminants.bounded_log(v, None) if k in _BOUNDED_LOG_KEYS and isinstance(v, (int, float))
                else _bound_logs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_bound_logs(item) for item in value]
    return value


def _first_page(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Whole rows when they fit _PAGE_BYTES. Otherwise each row's nested row lists show as counts (result_read
    returns rows whole), and then as many rows as fit."""
    if len(json.dumps(rows)) > _PAGE_BYTES:
        rows = [{k: f"{len(v)} entries; result_read returns this row whole" if _is_rows(v) else v
                 for k, v in row.items()} for row in rows]
    return _rows_that_fit(rows)


def result_read(
    handle: str = "", offset: int = 0, limit: int = _PAGE, page: str | None = None,
) -> dict[str, Any]:
    if not isinstance(handle, str) or not handle.strip():
        return _refuse("unknown_handle", handle=handle)
    rec, token = current_tool_session(), handle.strip()
    stored = load_handle(rec, token) if rec is not None else None
    try:
        rows = _handle_page_rows(stored, page) if stored else None
    except ValueError as error:
        if str(error) == "unknown_handle_page":
            return _refuse("unknown_handle_page", handle=handle, page=page)
        rows = None
    except (KeyError, TypeError):
        rows = None
    if stored is None or rows is None:
        return _refuse("unknown_handle", handle=handle)
    try:
        off = max(0, int(offset))
    except (TypeError, ValueError):
        off = 0
    try:
        lim = int(limit)
    except (TypeError, ValueError):
        lim = _PAGE
    lim = max(0, min(lim, _LIM))
    window = _rows_that_fit(rows[off:off + lim])
    return {
        "available": True, "source_basis": stored.get("source_basis"),
        "handle": token, "total": len(rows), "offset": off,
        "returned": len(window), "data": {"rows": window},
    }


def _handle_page_rows(stored: dict[str, Any], page: str | None) -> list[dict[str, Any]]:
    """Named page on handle exact, or the primary list when page is omitted."""
    if page is None or (isinstance(page, str) and not page.strip()):
        return handle_rows(stored)
    token = str(page).strip()
    if token not in {"steps", "top_k_sequences"}:
        raise ValueError("unknown_handle_page")
    exact = stored.get("exact") if isinstance(stored, dict) else None
    rows = exact.get(token) if isinstance(exact, dict) else None
    if not isinstance(rows, list):
        return []
    return [item for item in rows if isinstance(item, dict)]


def to_contract(raw: dict[str, Any], source_basis: str | None) -> dict[str, Any]:
    data = raw["data"]
    if not data.get("success"):
        return {"available": False, "refusal": data.get("error_code") or "tool_exception", "data": data}
    out: dict[str, Any] = {"available": True, "data": data}
    if source_basis:
        out["source_basis"] = source_basis
    return out


# One stored campaign row carries its plant's whole provenance, about 20 KB, so a single stored selling price cost the
# model 5,400 tokens and the 60 PVC plants 240,000. The model sees one line per row; result_read returns a row whole.
_CAMPAIGN_BASIS = "campaign_process_rows"
_CAMPAIGN_LINE_FIELDS = (
    "rank", "is_frontier", "dissolution_temperature_c", "msp_usd_per_kg", "gwp_kg_co2e_per_kg",
    "tci_usd", "aoc_usd_per_yr",
)
_CAMPAIGN_FEW_ROWS = 3
_CAMPAIGN_FEW_FIELDS = (
    "total_energy_mj_per_kg", "electricity_mj_per_kg", "heating_mj_per_kg", "cooling_mj_per_kg",
    "etox_ctue_per_kg", "htc_ctuh_per_kg", "htnc_ctuh_per_kg", "water_consumed_m3_per_yr",
    "waste_generated_kg_per_yr", "can_cite_as_validated_process",
)
_CAMPAIGN_VIEW_DROPS = frozenset({
    "append_log_fingerprint", "campaign_definition_schema", "campaign_basis_projection",
})


def _campaign_line(index: int, row: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    nested = row.get("comparison_row") if isinstance(row.get("comparison_row"), dict) else {}
    def pick(*names: str) -> Any:
        for source in (row, nested):
            for name in names:
                if source.get(name) is not None:
                    return source[name]
        return None
    line = {
        "row": index, "polymer": pick("target_polymer", "polymer"),
        "solvent": pick("solvent_public_identity", "solvent"),
    }
    if pick("outcome") not in (None, "success"):
        line["outcome"], line["error_type"] = pick("outcome"), pick("error_type")
    for name in fields:
        value = pick(name)
        if value is not None:
            line[name] = value
    if fields is not _CAMPAIGN_LINE_FIELDS:  # a few rows: what the answer must say about the run's standing
        standing = nested.get("live_parameter_standing") or (row.get("standing") or {}).get("live_parameter_standing")
        if isinstance(standing, dict):
            line["provisional_parameters"] = standing.get("provisional_parameters")
            if standing.get("chemist_signoff_required"):
                line["chemist_signoff_note"] = standing.get("chemist_signoff_note")
        coverage = pick("lca_coverage")
        if isinstance(coverage, dict):
            line["lca_coverage"] = {
                k: coverage[k] for k in ("status", "lca_metrics_status", "metric_coverage_status") if k in coverage
            } or coverage
        config = row.get("config_normalized_twelve")
        if isinstance(config, dict) and config.get("solvent_price") is not None:
            line["solvent_price_usd_per_kg"] = config["solvent_price"]
    return line


def _campaign_basis_view(basis: Any) -> Any:
    roles = (basis or {}).get("field_role") if isinstance(basis, dict) else None
    if not isinstance(roles, dict):
        return basis
    public = [k for k, v in roles.items() if isinstance(v, dict) and v.get("projection") == "fixed_fields"]
    return {
        "held": {k: roles[k].get("value") for k in public},
        "varies_by_row": sorted(k for k, v in roles.items() if isinstance(v, dict) and v.get("role") != "held"),
        "other_held_fields": sum(
            isinstance(v, dict) and v.get("role") == "held" for v in roles.values()) - len(public),
    }


def _campaign_view(name: str, basis: str, data: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = _CAMPAIGN_LINE_FIELDS + (_CAMPAIGN_FEW_FIELDS if len(rows) <= _CAMPAIGN_FEW_ROWS else ())
    top = _rows_that_fit([_campaign_line(n, row, fields) for n, row in enumerate(rows)])
    rest: dict[str, Any] = {}
    for key, value in data.items():
        if key in _CAMPAIGN_VIEW_DROPS or (_is_rows(value) and key not in _COMPACT_KEEP_LISTS):
            continue
        if key == "campaign_basis":
            value = _campaign_basis_view(value)
        elif isinstance(value, dict) and {"msp_usd_per_kg", "solvent"} <= set(value):
            value = _campaign_line(0, value, _CAMPAIGN_LINE_FIELDS)
            value.pop("row", None)
        rest[key] = value
    return {
        "available": True, "source_basis": basis, "handle": name,
        "total": len(rows), "shown": len(top), "top": top,
        "row_view": "one line per stored plant; result_read(handle, offset=row, limit=1) returns that row whole",
        "data": rest,
    }


def _issue_handle(record, tool, basis, data, payload, display=None):
    key = primary_row_key(data)
    n_rows = len(data[key]) if key else 0
    page_over = bool(key and n_rows > _PAGE)
    json_over = len(json.dumps(data)) > _BYTE
    always = tool in _ALWAYS_HANDLE_TOOLS and key is not None
    if tool in _PROCESS_ECONOMICS_HANDLE_TOOLS:
        over = page_over
    else:
        over = page_over or json_over
    if not over and not always:
        return payload
    if record is None:
        if always and not over:
            return payload
        return _refuse("unaddressable_result", detail="no bound session", tool=tool)
    try:
        name = store_handle(record, tool=tool, source_basis=basis, data=data, display=display)
    except ValueError:
        if always and not over:
            return payload
        return _refuse(
            "unaddressable_result",
            detail="result crossed a handle threshold with no primary row list",
            tool=tool,
        )
    if basis == _CAMPAIGN_BASIS:
        return _campaign_view(name, basis, data, handle_rows(load_handle(record, name)))
    if always and not over:
        return {**payload, "handle": name, "total": n_rows}
    rows = handle_rows(load_handle(record, name))
    top = _first_page(rows[:_PAGE])
    rest = {k: v for k, v in data.items() if k in _COMPACT_KEEP_LISTS or not _is_rows(v)}
    return {
        "available": True, "source_basis": basis, "handle": name,
        "total": len(rows), "shown": len(top), "top": top, "data": rest,
    }
