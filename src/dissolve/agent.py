"""The agent: the flat tool registry, the one generic tool wrapper the model calls through, and the turn loop."""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
from collections.abc import Mapping as AbcMapping
from collections.abc import Sequence as AbcSeq
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType, UnionType
from typing import (
    Any,
    Callable,
    Literal,
    NamedTuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from dissolve.answer_text import _complete_tables, _plain_math
from dissolve.contracts import parse_tool_result
from dissolve.prompt import SYSTEM_PROMPT
from dissolve.providers import _LENGTH_REASONS, MissingProviderKey, complete
from dissolve.session import (
    CompactionBudgetError,
    append_reported,
    bind_handle_rows,
    bind_tool_session,
    compact_messages,
    context_window,
    current_tool_session,
    engine_kwargs_for_handle,
    load_handle,
    note_in_play,
    open_turn_record,
    primary_row_key,
    record_tool_call,
)
from dissolve.thermodynamics import expand_polymer_identity, get_available_solvents
from dissolve.tool_results import _PAGE, _bound_logs, _issue_handle, _refuse, result_read, to_contract

from . import (
    analysis,
    calculate as calculation,
    contaminant_search,
    contaminant_workbook,
    contaminants,
    research,
    safety,
    separation,
    tea,
    tea_tornado,
    thermodynamics,
    waste_pathway,
)

# --- registry: The flat tool registry. Every tool, one list, no routing.
#
# v11 put these behind ten specialists, each with its own prompt, policy, context
# projector, plan validator and completion requirements — so reaching a tool meant
# a routing decision, and a routing decision is a second thing that can be wrong.
# Here they are flat. The model sees all of them and picks.
#
# Nothing in this file decides anything. It imports functions and lists them. If
# you find yourself adding a condition here, that is routing coming back.
#
# PROVENANCE: every tool returns the v11 envelope from `contracts.py` —
# `{"display": str, "data": {...}}` on success, with `success: false` and an
# `error_code` on refusal. The `basis` hook the flat harness will want is not
# uniformly present yet: some tools state their source inside `data`
# (`source_table`, `cache_match_status`, `provenance`, `evidence_class`) and some
# do not. That is deliberate for now — the tools are ported raw and unedited
# beyond decoupling, so what they claim about their own sources is exactly what
# v11 claimed. Normalising that into one declared `basis` enum is a later pass,
# and doing it now would mean inventing provenance for tools that never stated it.



class Tool(NamedTuple):
    name: str
    fn: Callable[..., str]
    engine: str
    summary: str


def _s(fn: Callable[..., Any]) -> str:
    doc = (fn.__doc__ or "").strip().splitlines()
    return doc[0] if doc else ""


def _t(fn: Callable[..., Any], engine: str) -> Tool:
    return Tool(fn.__name__, fn, engine, _s(fn))


REGISTRY: tuple[Tool, ...] = tuple([
    # --- thermodynamics: grid query and separation screens ---
    _t(thermodynamics.solubility_query, "thermodynamics"),
    _t(thermodynamics.screen_polymer_separation, "thermodynamics"),
    _t(thermodynamics.screen_pairwise_solubility_overlap, "thermodynamics"),
    # --- separation: routes, precipitation protocol, membership ---
    _t(separation.resolve_polymer_data_scope, "separation"),
    _t(separation.lookup_material_database_membership, "separation"),
    _t(separation.plan_multistage_separation, "separation"),
    _t(separation.screen_precipitation_order, "separation"),
    _t(separation.screen_cool_then_reheat_getter, "separation"),
    # --- safety ---
    _t(safety.get_solvent_safety_card, "safety"),
    _t(safety.compare_solvent_safety_at_conditions, "safety"),
    _t(safety.screen_green_solvent_candidates, "safety"),
    _t(safety.screen_route_solvent_substitutions, "safety"),
    _t(safety.fetch_solvent_safety_by_cid, "safety"),
    # --- TEA / LCA ---
    _t(tea.evaluate_process, "tea"),
    _t(tea.rank_landscape, "tea"),
    # --- waste-management pathway: washes, downstream technology, profit, emissions, circularity ---
    _t(waste_pathway.optimize_waste_pathway, "pathway"),
    _t(tea_tornado.tea_tornado, "pathway"),  # TEA/LCA sensitivity of one wash; reports its TEA basis like the pathway tool
    # --- Hansen parameters, thermal properties, numeric analysis ---
    _t(analysis.lookup_hansen_parameters, "analysis"),
    _t(analysis.screen_hansen_compatibility, "analysis"),
    _t(analysis.lookup_glass_transition, "analysis"),
    _t(analysis.list_thermal_evidence, "analysis"),
    _t(analysis.analyze_numeric_samples, "analysis"),
    _t(calculation.calculate, "analysis"),  # differences, ratios, counts and extremes of tool values
    # --- contaminant removal ---
    _t(contaminant_workbook.screen_contaminant_leaching, "contaminants"),
    _t(contaminant_workbook.screen_contaminant_strap_removal, "contaminants"),
    _t(contaminant_workbook.compare_contaminant_removal_modes, "contaminants"),
    _t(contaminants.screen_contaminant_partitioning, "contaminants"),
    _t(contaminants.lookup_plastchem_contaminants, "contaminants"),
    _t(contaminant_search.find_plastchem_contaminants, "contaminants"),
    # --- retrieval-augmented literature ---
    _t(research.search_scholarly_literature, "research"),
    _t(research.search_patent_literature, "research"),
    _t(research.ingest_literature_documents, "research"),
    _t(research.search_literature_corpus, "research"),
    _t(research.inspect_literature_corpus, "research"),
])

BY_NAME: dict[str, Tool] = {t.name: t for t in REGISTRY}


def call(name: str, /, **kwargs: Any) -> str:
    """Invoke a registered tool by name. Unknown name raises — it never guesses."""
    if name not in BY_NAME:
        raise KeyError(f"no such tool: {name!r}")
    return BY_NAME[name].fn(**kwargs)


# --- agent_tools: One generic wrapper, result_read, source_basis, handle issue, system prompt.


PUBCHEM = frozenset({
    "get_solvent_safety_card", "compare_solvent_safety_at_conditions",
    "screen_route_solvent_substitutions",
})
CONSUMERS = frozenset({"compare_solvent_safety_at_conditions"})
_OMIT = frozenset({"temperature_step_c", "save_to_corpus", "strict_question", "strict_verifier"})
# Closed keep-out. Not a /literature mode. Retrieval-then-ingest is a later
# spec with an owner decision and a floor re-derive; it does not widen scholarly.
LITERATURE_INGEST_TOOLS = frozenset({
    "ingest_literature_documents",
})
LITERATURE_CORPUS_TOOLS = frozenset({
    "search_literature_corpus",
    "inspect_literature_corpus",
})
LITERATURE_NETWORK_TOOLS = frozenset({
    "search_scholarly_literature",
    "search_patent_literature",
})
# Named scholarly surface: corpus plus network. Ingest is not a member.
LITERATURE_SCHOLARLY_TOOLS = LITERATURE_CORPUS_TOOLS | LITERATURE_NETWORK_TOOLS
LITERATURE_MODE_SURFACE = {
    "off": frozenset(),
    "corpus": LITERATURE_CORPUS_TOOLS,
    "strict": LITERATURE_CORPUS_TOOLS,  # the corpus, answered only from passages the strict verifier accepts
    "scholarly": LITERATURE_SCHOLARLY_TOOLS,
}
LITERATURE_AGENT_TOOLS = (
    LITERATURE_INGEST_TOOLS | LITERATURE_CORPUS_TOOLS | LITERATURE_NETWORK_TOOLS
)
_POLY_ARGS = ("polymers", "feed_polymers", "target_polymer", "target_polymers")
_POLY_KEYS = ("polymer", "polymer_id", "target_polymer", "dissolved_polymer")
_ENGINE_BASIS = {
    "thermodynamics": "cosmo_rs_grid", "separation": "cosmo_rs_grid",
    "contaminants": "contaminant_workbook", "research": "provider_metadata",
}


def _tea_basis(data: dict[str, Any]) -> str | None:
    rows = [r for r in (data.get("comparison_rows") or []) if isinstance(r, dict)]
    modes = [str(r.get("engine_mode") or "") for r in rows] or [str(data.get("engine_mode") or "")]
    stats = [str(r.get("cache_match_status") or "") for r in rows] or [str(data.get("cache_match_status") or "")]
    analog = (
        any(s == "surrogate" or m == "screening_estimate" for m, s in zip(modes, stats))
        or data.get("cache_match_status") == "surrogate"
        or data.get("engine_mode") == "screening_estimate"
    )
    live = "live" in modes or data.get("engine_mode") == "live"
    if analog:
        return "tea_screening_analog"
    if live:
        return "tea_live"
    if data.get("cache_match_status") == "exact" or "cache" in modes or data.get("engine_mode") == "cache":
        return "tea_cache_exact"
    if (
        data.get("engine_mode") == "campaign"
        or "campaign" in modes
        or str(data.get("source") or "").strip().casefold() == "campaign"
    ):
        return "campaign_process_rows"
    return None

def _pubchem_contributed(obj: Any) -> bool:
    if isinstance(obj, list):
        return any(_pubchem_contributed(x) for x in obj)
    if not isinstance(obj, dict):
        return False
    prov = obj.get("provenance")
    if isinstance(prov, dict) and (
        prov.get("pubchem") or prov.get("pubchem_failed_headings")
        or prov.get("pubchem_heading_errors")
    ):
        failed = list(prov.get("pubchem_failed_headings") or ())
        if len(failed) < 8 and (failed or prov.get("pubchem")):
            return True
    return any(_pubchem_contributed(v) for v in obj.values())

def _snapshot_origin(data: dict[str, Any]) -> bool:
    """True when a result's PubChem fields came from DISSOLVE's cached snapshot. The safety tools stamp each field's
    origin, often inside per-solvent rows, so every level is searched; a live stamp anywhere means live."""
    origins, stack = set(), [data]
    while stack:
        obj = stack.pop()
        if isinstance(obj, list):
            stack.extend(obj)
        elif isinstance(obj, dict):
            if obj.get("pubchem_source") in ("snapshot", "live"):
                origins.add(obj["pubchem_source"])
            stamps = obj.get("field_origin")
            if isinstance(stamps, dict):
                origins.update(s["source"] for s in stamps.values()
                               if isinstance(s, dict) and s.get("source") in ("snapshot", "live"))
            stack.extend(obj.values())
    return "snapshot" in origins and "live" not in origins

def source_basis_for(name: str, data: dict[str, Any], kwargs: dict[str, Any]) -> str | None:
    if name == "lookup_material_database_membership":
        return "identity_registry"
    if name == "screen_contaminant_partitioning":
        return "opencosmo_24a"
    if name == "find_plastchem_contaminants":  # identities and SMILES-derived features, not predictions
        return "plastchem_identity"
    if name == "lookup_plastchem_contaminants":  # with a solvent it also gives openCOSMO-RS predictions
        return "opencosmo_24a" if kwargs.get("solvent") else "plastchem_identity"
    if (
        name == "rank_landscape"
        and str(data.get("source") or "").strip().casefold() == "planner_routes"
    ):
        return "cosmo_rs_grid"
    eng = BY_NAME[name].engine
    if eng == "pathway":
        return data.get("basis")  # the TEA basis of the washes the answer rests on: tea_live or tea_cache_exact
    if eng == "safety":
        if name == "fetch_solvent_safety_by_cid":
            return "pubchem_live"
        if kwargs.get("include_pubchem") is True and _pubchem_contributed(data) and not _snapshot_origin(data):
            return "pubchem_live"
        return "safety_local"
    if eng == "tea":
        return _tea_basis(data)
    if eng == "analysis":
        ev = data.get("evidence_class")
        return "hsp_fallback" if ev == "hsp_random_forest_fallback" else (str(ev) if ev else "analysis_asset")
    return _ENGINE_BASIS.get(eng)

def _ptype(ann: Any) -> dict[str, Any]:
    origin, args = get_origin(ann), get_args(ann)
    if origin is Literal:
        return {"type": "string", "enum": [str(v) for v in args]}
    if origin in (Union, UnionType):
        non = [a for a in args if a is not type(None)]
        if len(non) == 1:
            return _ptype(non[0])
        variants = [p for a in non if (p := _ptype(a))]
        if not variants:
            return {}
        return variants[0] if len(variants) == 1 else {"anyOf": variants}
    if origin in (list, tuple, AbcSeq):
        out: dict[str, Any] = {"type": "array"}
        if args and (item := _ptype(args[0])):
            out["items"] = item
        return out
    if origin in (dict, AbcMapping):
        return {"type": "object"}
    return {bool: {"type": "boolean"}, int: {"type": "integer"}, float: {"type": "number"}, str: {"type": "string"}}.get(ann, {})

def literature_agent_mode(session: Any = None) -> str:
    """off | corpus | strict | scholarly. Absent or junk is off. Not a registry filter."""
    if session is None:
        session = current_tool_session()
    if not isinstance(session, dict):
        return "off"
    stored = session.get("literature_mode")
    if isinstance(stored, dict):
        token = str(stored.get("mode") or "").strip().casefold()
    else:
        token = str(stored or "").strip().casefold()
    if token in {"corpus", "strict", "scholarly"}:
        return token
    return "off"


def offered_literature_names(session: Any = None) -> frozenset[str]:
    """Literature names offered for this session. Never ingest."""
    return LITERATURE_MODE_SURFACE[literature_agent_mode(session)]


def tea_switched_off() -> bool:
    """True where the deployment switches TEA off (DISSOLVE_WEB_DISABLE lists tea, as the hosted image does): there is
    no live TEA engine, so the tools that need one are not offered and rank_landscape ranks planner routes only."""
    return "tea" in {item.strip().casefold() for item in os.getenv("DISSOLVE_WEB_DISABLE", "").split(",")}


#: Tools that cost a process with the live TEA engine: none is offered or run where the deployment switches TEA off.
_TEA_BACKED_TOOLS = frozenset({"evaluate_process", "optimize_waste_pathway", "tea_tornado"})


def _tea_call_switched_off(name: str, kwargs: dict[str, Any]) -> bool:
    if not tea_switched_off():
        return False
    if name in _TEA_BACKED_TOOLS:
        return True
    return name == "rank_landscape" and str(kwargs.get("source") or "process_rows").strip().casefold() != "planner_routes"


def offered_tool_names(session: Any = None) -> frozenset[str]:
    """The tools the model is offered: the registry without the literature tools, plus the ones this session's
    /literature mode adds (never ingest), and without the tools that need live TEA where that is switched off."""
    names = {spec.name for spec in REGISTRY}
    names -= LITERATURE_AGENT_TOOLS
    names |= offered_literature_names(session)
    if tea_switched_off():
        names -= _TEA_BACKED_TOOLS
    return frozenset(names)


def _schema_item(spec: Any) -> dict[str, Any]:
    props, req = {}, []
    try:
        hints = get_type_hints(spec.fn)
    except Exception:
        hints = {}
    for n, p in inspect.signature(spec.fn).parameters.items():
        if n in _OMIT or p.kind is p.VAR_KEYWORD:
            continue
        props[n] = _ptype(hints.get(n, p.annotation))
        if spec.name in PUBCHEM and n == "include_pubchem":
            props[n] = {**props[n], "type": "boolean", "default": False}
        elif p.default is not inspect.Parameter.empty and isinstance(
            p.default, (bool, int, float, str)
        ):
            props[n]["default"] = p.default
        if p.default is inspect.Parameter.empty:
            req.append(n)
        else:
            # an optional argument may be sent as null, which means "not given" (dropped before the tool runs)
            prop = props[n]
            if isinstance(prop.get("type"), str):
                prop["type"] = [prop["type"], "null"]
                if "enum" in prop:
                    prop["enum"] = [*prop["enum"], None]
            elif "anyOf" in prop:
                prop["anyOf"] = [*prop["anyOf"], {"type": "null"}]
    if spec.name in CONSUMERS:
        props["handle"] = {"type": "string"}
    item: dict[str, Any] = {
        "name": spec.name,
        "description": spec.summary,
        "parameters": {"type": "object", "properties": props},
    }
    if req:
        item["parameters"]["required"] = req
    return item


def tool_schema_for(name: str) -> dict[str, Any]:
    """Schema for one registry name. Not an offer; ingest stays inspectable."""
    return _schema_item(BY_NAME[name])


def tool_schemas(session: Any = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{
        "name": "result_read",
        "description": "Page exact stored rows of a handle. Does not issue a second handle.",
        "parameters": {"type": "object", "properties": {
            "handle": {"type": "string"}, "offset": {"type": "integer", "default": 0},
            "limit": {"type": "integer", "default": _PAGE},
            "page": {"type": "string", "enum": ["steps", "top_k_sequences"]},
        }, "required": ["handle"]},
    }]
    offered = offered_tool_names(session)
    for spec in REGISTRY:
        if spec.name not in offered:
            continue
        out.append(_schema_item(spec))
    return out

def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return len(a) + len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(cur[j] + 1, prev[j + 1] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]

def _near_miss(data: dict[str, Any]) -> list[str]:
    queries = [str(x).casefold() for x in (data.get("unsupported_solvents") or ()) if x]
    if not queries and data.get("solvent_name"):
        queries = [str(data["solvent_name"]).casefold()]
    roster, picked = sorted(get_available_solvents()), []
    for q in queries:
        if len(q) >= 4:
            for n in roster:
                cf = n.casefold()
                if (cf.startswith(q) or q.startswith(cf)) and n not in picked:
                    picked.append(n)
                    if len(picked) >= 5:
                        return picked
        for n in roster:
            if _lev(q, n.casefold()) <= 2 and n not in picked:
                picked.append(n)
                if len(picked) >= 5:
                    return picked
    return picked[:5]

def _ambiguous(kwargs: dict[str, Any], data: dict[str, Any]) -> dict[str, Any] | None:
    key, ids = primary_row_key(data), set()
    for row in (data.get(key) if key else []) or []:
        if not isinstance(row, dict):
            continue
        for k in _POLY_KEYS:
            v = row.get(k)
            if isinstance(v, str) and v:
                ids.update(expand_polymer_identity(v) or (v,))
    if not ids:
        return None
    for arg in _POLY_ARGS:
        val = kwargs.get(arg)
        if val is None and arg not in kwargs:
            continue
        for n in (val if isinstance(val, (list, tuple)) else (val,)):
            if not isinstance(n, str):
                continue
            exp = expand_polymer_identity(n)
            if len(exp) > 1 and set(exp) - ids:
                return _refuse(
                    "ambiguous_polymer", requested=n, roster=list(exp),
                    detail="this name names more than one stored-grid polymer",
                )
    return None


_ARGUMENT_ERROR = re.compile(
    r"^(\w+)\(\) (?:missing \d+ required (?:positional |keyword-only )?arguments?: (.+)"
    r"|got an unexpected keyword argument '(\w+)')$")


def _argument_refusal(name: str, error: TypeError) -> dict[str, Any] | None:
    """A call whose arguments do not fit the tool's own signature, said in words the model can act on. A Python
    TypeError ("screen_contaminant_partitioning() missing 1 required positional argument: 'solvent'") cost the
    bisphenol A question a round and told the model nothing it could fix (2026-10-05). Errors raised deeper inside a
    tool name another function and stay tool_exception."""
    fn, hit = BY_NAME[name].fn, _ARGUMENT_ERROR.match(str(error))
    if hit is None or hit.group(1) != fn.__name__:
        return None
    params = inspect.signature(fn).parameters
    required = [key for key, param in params.items() if param.default is inspect.Parameter.empty
                and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)]
    if hit.group(3):
        return _refuse("unexpected_argument", tool=name, unexpected=hit.group(3), accepted=list(params),
                       detail=f"{name} takes no argument {hit.group(3)!r}; it accepts {', '.join(params)}.")
    missing = re.findall(r"'(\w+)'", hit.group(2))
    return _refuse("missing_argument", tool=name, missing=missing, required=required,
                   detail=f"{name} needs {', '.join(missing)}; call it again with every required argument "
                          f"({', '.join(required)}).")


def _invoke(name, kwargs):
    try:
        return parse_tool_result(call(name, **kwargs)), None
    except KeyError as e:
        return None, _refuse("tool_exception", error=f"KeyError: {e}")
    except TypeError as e:
        return None, _argument_refusal(name, e) or _refuse("tool_exception", error=f"TypeError: {e}")
    except Exception as e:
        return None, _refuse("tool_exception", error=f"{type(e).__name__}: {e}")

def _emit(name, kwargs, out, exact, handle=None, display=None, source_basis=None):
    # display is stored with the handle or inside exact, so it is not used here; the web app passes these by position
    rec = current_tool_session()
    if rec is not None:
        record_tool_call(rec, tool=name, args=kwargs, exact=exact, handle=handle, source_basis=source_basis)
        note_in_play(rec, kwargs)
        append_reported(rec, out)
    return out

def _without_empty_optionals(name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The call without optional arguments sent empty ('', [], {}): an empty optional argument means "not given".

    Some models fill in every argument of a call and write the ones they do not use as "" or [] (2026-10-13: 159 of
    184 calculate calls of one model were refused for b=[] or a_from=""). Required arguments are left as sent, so a
    tool still refuses an empty required one in its own words; so are 0 and false, which are values."""
    params = inspect.signature(BY_NAME[name].fn).parameters.values()
    optional = {p.name for p in params if p.default is not inspect.Parameter.empty}
    return {key: value for key, value in kwargs.items()
            if not (key in optional and (value is None or value in ("", [], {})
                                         or (isinstance(value, str) and not value.strip())))}


_MAX_CALLS_PER_REPLY = 32


def _guarded_calls(calls: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """The tool calls of one reply that are run, and a note on the ones that are not.

    A call identical to an earlier one in the same reply (same tool, same arguments) is not run again, and no more
    than _MAX_CALLS_PER_REPLY distinct calls run per reply; the rest can be sent in the next reply. 2026-10-14: one
    model's reply repeated one call 2,791 times; all ran, the chat grew past any window and the turn ended in a
    compaction error. The note goes with the first result so the model knows what was not run."""
    kept, seen, repeats = [], set(), 0
    for call in calls:
        key = (call.get("name"), json.dumps(call.get("args"), sort_keys=True, default=str))
        if key in seen:
            repeats += 1
            continue
        seen.add(key)
        kept.append(call)
    over = max(0, len(kept) - _MAX_CALLS_PER_REPLY)
    kept = kept[:_MAX_CALLS_PER_REPLY]
    parts = []
    if repeats:
        parts.append(f"{repeats} call(s) identical to an earlier call in this reply were not run again")
    if over:
        parts.append(f"{over} call(s) beyond the limit of {_MAX_CALLS_PER_REPLY} per reply were not run; "
                     "send the ones still needed in your next reply")
    return kept, "; ".join(parts)


@lru_cache(maxsize=128)
def _argument_kinds(spec: Tool) -> AbcMapping[str, frozenset[str]]:
    """The JSON types each argument of a tool takes, by its schema."""
    kinds = {}
    for name, prop in _schema_item(spec)["parameters"]["properties"].items():
        types = [part.get("type") for part in prop.get("anyOf") or [prop]]
        kinds[name] = frozenset(t for item in types for t in (item if isinstance(item, list) else [item]) if t)
    return MappingProxyType(kinds)


def _with_json_text_decoded(name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The call with a non-text argument that arrived as its JSON text decoded: '["PVC"]' becomes ["PVC"], '100'
    becomes 100, and 'true' or 'True' becomes True.

    Some models write structured and scalar arguments as strings holding their JSON (2026-10-14: one model sent every
    list, and some numbers and booleans, this way and was refused until the reply cap). Only an argument whose schema
    does not take a string is decoded, and only when the text parses to a kind of value the schema takes (a list, an
    object, an integer, a number or a boolean; a boolean in any letter case, as 'False' sent as text would otherwise
    read as on); anything else is left as sent, so the tool still refuses it in its own words."""
    accepted = _argument_kinds(BY_NAME[name])
    out = dict(kwargs)
    for key, value in kwargs.items():
        if not isinstance(value, str) or key not in accepted:
            continue
        kinds = accepted[key]
        if "string" in kinds or not kinds & {"array", "object", "integer", "number", "boolean"}:
            continue
        if "boolean" in kinds and value.strip().lower() in ("true", "false"):
            out[key] = value.strip().lower() == "true"      # 'True' and 'False' too, as some models write them
            continue
        try:
            parsed = json.loads(value)
        except ValueError:
            continue
        kind = ("boolean" if isinstance(parsed, bool) else "array" if isinstance(parsed, list)
                else "object" if isinstance(parsed, dict) else "integer" if isinstance(parsed, int)
                else "number" if isinstance(parsed, float) else None)
        if kind in kinds or (kind == "integer" and "number" in kinds):
            out[key] = parsed
    return out


def dispatch(name: str, **kwargs: Any) -> dict[str, Any]:
    if name == "result_read":
        h = kwargs.get("handle")
        out = result_read(
            handle=h if isinstance(h, str) else "",
            offset=kwargs.get("offset", 0), limit=kwargs.get("limit", _PAGE),
            page=kwargs.get("page"),
        )
        token = h.strip() if isinstance(h, str) and h.strip() else None
        rec = current_tool_session()
        stored = load_handle(rec, token) if rec is not None and token else None
        if stored is not None and out.get("available"):
            return _emit(name, kwargs, out, out, token, source_basis=stored.get("source_basis"))
        return _emit(name, kwargs, out, out)
    if name not in BY_NAME:
        out = _refuse("unknown_tool", name=name)
        return _emit(name, kwargs, out, out)
    kwargs = _without_empty_optionals(name, _with_json_text_decoded(name, kwargs))
    if name in LITERATURE_AGENT_TOOLS and name not in offered_tool_names(current_tool_session()):
        out = _refuse(
            "literature_tools_not_offered",
            name=name,
            literature_mode=literature_agent_mode(current_tool_session()),
        )
        return _emit(name, kwargs, out, out)
    if _tea_call_switched_off(name, kwargs):
        out = _refuse(
            "tea_switched_off",
            name=name,
            detail=(
                "TEA is switched off on this deployment: no cost, selling price or GWP can be computed here. "
                "rank_landscape still ranks planner routes (source=planner_routes)."
            ),
        )
        return _emit(name, kwargs, out, out)
    record, call_kwargs, bind = current_tool_session(), dict(kwargs), None
    if name in CONSUMERS:
        if "handle" in kwargs:
            token = kwargs.get("handle")
            if not isinstance(token, str) or not token.strip():
                out = _refuse("no_upstream_candidates")
                return _emit(name, kwargs, out, out)
            bind, call_kwargs = engine_kwargs_for_handle({**kwargs, "handle": token.strip()})
            if record is None or load_handle(record, bind) is None:
                out = _refuse("no_upstream_candidates")
                return _emit(name, kwargs, out, out)
        elif kwargs.get("candidates") is None:
            out = _refuse("no_upstream_candidates")
            return _emit(name, kwargs, out, out)
    if name in PUBCHEM and call_kwargs.get("include_pubchem") is None:
        call_kwargs["include_pubchem"] = False
    if name in LITERATURE_NETWORK_TOOLS:
        call_kwargs["save_to_corpus"] = False
    if name == "search_literature_corpus" and literature_agent_mode(record) == "strict":
        turn = _TURN_MODEL.get()
        if turn is None:
            out = _refuse("strict_verification_unavailable",
                          detail="/literature strict checks passages with the turn's model; no turn is running")
            return _emit(name, kwargs, out, out)
        call_kwargs["strict_question"] = turn.question
        call_kwargs["strict_verifier"] = _strict_verifier(turn)
    if bind:
        try:
            with bind_handle_rows(record, bind):
                parsed, err = _invoke(name, call_kwargs)
        except (KeyError, ValueError):
            out = _refuse("no_upstream_candidates")
            return _emit(name, kwargs, out, out)
    else:
        parsed, err = _invoke(name, call_kwargs)
    if err:
        return _emit(name, kwargs, err, err)
    parsed = {**parsed, "data": _bound_logs(parsed["data"])}
    data = parsed["data"]
    if not data.get("success"):
        out = to_contract(parsed, None)
        if out.get("refusal") == "unknown_solvents" and not (data.get("near_miss_solvents") or data.get("suggested_solvents")):
            out["near_miss_solvents"] = _near_miss(data)
        return _emit(name, kwargs, out, parsed)
    basis = source_basis_for(name, data, call_kwargs)
    if not basis:
        out = _refuse("no_honest_basis", tool=name)
        return _emit(name, kwargs, out, parsed)
    guard = _ambiguous(call_kwargs, data)
    if guard:
        return _emit(name, kwargs, guard, parsed, source_basis=basis)
    payload = _issue_handle(record, name, basis, data, to_contract(parsed, basis), parsed.get("display"))
    handle = payload.get("handle") if payload.get("available") else None
    if handle:
        return _emit(name, kwargs, payload, None, handle, source_basis=basis)
    return _emit(name, kwargs, payload, parsed, source_basis=basis)


# --- agent_harness: The turn loop: one user turn runs tool calls until the model answers; `python -m dissolve.agent "question"` runs one.


@dataclass(frozen=True)
class ToolEvent:
    name: str
    args: dict
    result: dict

@dataclass(frozen=True)
class TurnResult:
    answer: str
    status: str
    tool_trace: list[ToolEvent]
    turn_record: str
    tool_rounds: int = 0
    usage: dict | None = None


_CUT_SHORT_RETRIES = 3
_CUT_SHORT_ANSWER = ("The model's provider stopped this answer before it was finished ({reason}), {tries} times in a "
                     "row, so no answer is shown rather than a fragment. The tool results are complete; ask again, or "
                     "switch model with /model.")
_LENGTH_LEAD = "_The answer was cut off at the model's output limit, so what follows is incomplete._\n\n"


def _until_finished(call, acc):
    """``call()``'s reply, asked again while a filter or a provider error cuts its final answer short (a token limit
    is not asked again: it would end the same way)."""
    reply = call()
    for _ in range(_CUT_SHORT_RETRIES):
        cut = reply.get("cut_short")
        if reply.get("tool_calls") or not cut or cut in _LENGTH_REASONS:
            return reply
        acc.append(reply.get("usage"))
        reply = call()
    return reply


def _fold_usage(acc):
    if not acc or any(item is None for item in acc):
        return None
    keys = {key for item in acc for key in item}
    return {key: sum(item[key] for item in acc if key in item) for key in keys}


# The tool-round limit per question, and what happens at it. "Which solvents can be used to separate bisphenol A from
# EVOH?" spent all 30 rounds on one-solvent lookups and ended with no answer, although its results already held one
# (2026-10-05). At the limit the model now writes once more, without tools, from the results it has. Raised from 30
# to 40 on 2026-10-13: a seven-tool question took one model 62 tool calls over all 30 rounds, and a case-study
# question had needed 33.
_TOOL_ROUNDS = 40
_CLOSING_NOTE = ("You have used all {rounds} tool rounds for this question and cannot call tools again. Answer now from "
                 "the tool results above only: give what they establish, say plainly what you could not check, and "
                 "do not invent values.")
_PARTIAL_LEAD = "_Tool limit reached ({rounds} rounds): this answer uses only what was retrieved before it._\n\n"


def _tool_round_cap() -> int:
    """_TOOL_ROUNDS, or DISSOLVE_MAX_TOOL_ROUNDS when set to a positive whole number (tests and drills)."""
    raw = (os.environ.get("DISSOLVE_MAX_TOOL_ROUNDS") or "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else _TOOL_ROUNDS


@dataclass
class _TurnModel:
    """The running turn's model and question, for the one tool that calls a model itself (/literature strict)."""
    model: str
    api_base: str | None
    api_key_env: str | None
    question: str
    usage: list


_TURN_MODEL: ContextVar[_TurnModel | None] = ContextVar("dissolve_turn_model", default=None)


@contextmanager
def _turn_model(turn: _TurnModel):
    token = _TURN_MODEL.set(turn)
    try:
        yield turn
    finally:
        _TURN_MODEL.reset(token)


def _strict_verifier(turn: _TurnModel) -> Callable[[str], str]:
    """One plain model call per check, on the turn's own model and key; its usage counts toward the turn's."""
    def verify(prompt: str) -> str:
        reply = complete([{"role": "user", "content": prompt}], [], model=turn.model, api_base=turn.api_base,
                         api_key_env=turn.api_key_env)
        turn.usage.append(reply.get("usage"))
        return reply.get("text") or ""
    return verify


def _provider_error_text(error: Exception) -> str:
    if isinstance(error, MissingProviderKey):
        return str(error)
    if type(error).__name__ == "RateLimitError":  # still limited after complete() waited: say so plainly
        return ("The model is busy right now: its provider's per-minute request limit for this site "
                "stayed used up for over two minutes. Please try again in a minute.")
    return f"provider error: {type(error).__name__}: {error}"


def _call_arguments(call: dict[str, Any]) -> dict[str, Any]:
    """A call's arguments. Some models encode them twice, so they can arrive as text; text that is not JSON is dropped."""
    args = call.get("args") or {}
    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError:
            return {}
    return args


def run_turn(
    query: str, *, session: dict, model: str, messages: list | None = None,
    on_event: Callable[[ToolEvent], None] | None = None,
    api_base: str | None = None, api_key_env: str | None = None,
    run_tool: Callable[..., dict[str, Any]] | None = None,
) -> TurnResult:
    """One user turn: tool calls until the model answers. ``run_tool`` stands in for dispatch, as the command line does
    to have a person confirm a plant first."""
    schemas = tool_schemas(session)
    msgs = [] if messages is None else messages
    if not msgs or msgs[0].get("role") != "system":
        msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    msgs.append({"role": "user", "content": query})
    trace: list[ToolEvent] = []
    rounds = 0
    acc = []
    cap = _tool_round_cap()

    def ask(sent: list, **more: Any) -> dict[str, Any]:
        return _until_finished(lambda: complete(
            sent, schemas, model=model, api_base=api_base, api_key_env=api_key_env, **more), acc)

    def finish(answer: str, status: str) -> TurnResult:
        return TurnResult(answer=answer, status=status, tool_trace=trace, turn_record=tid, tool_rounds=rounds,
                          usage=_fold_usage(acc))

    with bind_tool_session(session) as bound, _turn_model(_TurnModel(model, api_base, api_key_env, query, acc)):
        tid = open_turn_record(bound)
        for _ in range(cap):
            try:
                reply = ask(msgs)
            except Exception as e:
                return finish(_provider_error_text(e), "provider_error")
            acc.append(reply.get("usage"))
            calls, text = reply.get("tool_calls") or [], reply.get("text") or ""
            if not calls:
                cut = reply.get("cut_short")
                if cut and cut not in _LENGTH_REASONS:
                    text = _CUT_SHORT_ANSWER.format(reason=cut, tries=1 + _CUT_SHORT_RETRIES)
                else:
                    text = (_LENGTH_LEAD if cut else "") + _plain_math(_complete_tables(text))
                msgs.append({"role": "assistant", "content": text})
                return finish(text, "answer_cut_short" if cut else "ok")
            rounds += 1
            calls, guard_note = _guarded_calls(calls)
            msgs.append({"role": "assistant", "content": text, "tool_calls": calls})
            for n, call in enumerate(calls):
                args = _call_arguments(call)
                result = (run_tool or dispatch)(call["name"], **args)
                event = ToolEvent(name=call["name"], args=args, result=result)
                trace.append(event)
                if on_event:
                    on_event(event)
                msgs.append({
                    "role": "tool", "tool_call_id": call.get("id"), "name": call["name"],
                    "content": json.dumps({**result, "reply_note": guard_note} if guard_note and n == 0 else result),
                })
            try:
                compact_messages(msgs, bound, window=context_window(model))
            except CompactionBudgetError as e:
                return finish(str(e), "compaction_error")
        # The round limit: one closing call with no tools, so what was retrieved still becomes an answer.
        try:
            reply = ask(msgs + [{"role": "user", "content": _CLOSING_NOTE.format(rounds=cap)}], tool_choice="none")
        except Exception:  # noqa: BLE001  a failed closing call leaves the limit message, never a crash
            reply = {}
        else:
            acc.append(reply.get("usage"))
        text, cut = (reply.get("text") or "").strip(), reply.get("cut_short")
        if text and not reply.get("tool_calls") and (not cut or cut in _LENGTH_REASONS):
            text = _PARTIAL_LEAD.format(rounds=cap) + (_LENGTH_LEAD if cut else "") + _plain_math(_complete_tables(text))
            msgs.append({"role": "assistant", "content": text})
            return finish(text, "round_cap")
        return finish(f"round cap ({cap}) reached; see the tool trace for what was retrieved. No guessed answer.",
                      "round_cap")

def _main() -> None:
    import argparse

    from dissolve.cli import DEFAULT_MODEL, CliApp, _tool_event_summary, main
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        raise SystemExit(main())
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--model", default=DEFAULT_MODEL)
    ns = p.parse_args()
    app = CliApp(model_alias=ns.model, persist=True, quiet=True, require_key=False)
    result = app.ask(ns.query)
    for ev in result.tool_trace:
        print(f"tool  {_tool_event_summary(ev)}")
    print(result.answer)
    print(f"status={result.status}")
    raise SystemExit(0 if result.status == "ok" else 1)

if __name__ == "__main__":
    _main()
