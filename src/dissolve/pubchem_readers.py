"""Read the safety headings of a PubChem compound record, fetched live or kept from a pull."""

from __future__ import annotations

import json
import math
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

_HEADINGS = (
    "Flash Point", "Autoignition Temperature", "Vapor Pressure",
    "GHS Classification", "Non-Human Toxicity Values",
    "Environmental Biodegradation",
    "NIOSH Recommendations", "OSHA Standards",
)
_HEADING_ERROR_KEY = "_dissolve_heading_error"


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _number(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _request_json(url: str) -> dict[str, Any]:
    for attempt in range(3):
        request = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": "DISSOLVE/0.4"}
        )
        try:
            with urllib.request.urlopen(request, timeout=12) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(0.25 * (2 ** attempt))


@lru_cache(maxsize=2_048)
def _heading(cid: int, heading: str) -> dict[str, Any]:
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
        f"?heading={urllib.parse.quote(heading)}"
    )
    try:
        return _request_json(url)
    except Exception as error:
        if isinstance(error, (json.JSONDecodeError, UnicodeDecodeError)):
            failure_class = "parse"
        elif isinstance(error, urllib.error.HTTPError):
            failure_class = "http"
        elif (
            isinstance(error, (TimeoutError, socket.timeout))
            or (
                isinstance(error, urllib.error.URLError)
                and isinstance(error.reason, (TimeoutError, socket.timeout))
            )
        ):
            failure_class = "timeout"
        else:
            failure_class = "request"
        return {_HEADING_ERROR_KEY: {"failure_class": failure_class}}


def _strings(node: Any) -> list[str]:
    values: list[str] = []
    if isinstance(node, dict):
        for item in node.get("StringWithMarkup") or []:
            if isinstance(item, dict) and item.get("String"):
                values.append(str(item["String"]))
        if node.get("Number") is not None:
            number = node["Number"]
            values.append(f"{number} {node.get('Unit') or ''}".strip())
        for value in node.values():
            if isinstance(value, (dict, list)):
                values.extend(_strings(value))
    elif isinstance(node, list):
        for value in node:
            values.extend(_strings(value))
    return list(dict.fromkeys(re.sub(r"\s+", " ", value).strip() for value in values if value))


# --- PubChem heading readers. The snapshot builder (safety_snapshot.py) and live cards share them, so a value means
# the same thing whichever way it arrived. Each string keeps the source PubChem names for it, so a value can be
# checked against the other sources. Fixed 2026-09-25 after an audit of all 987 snapshot solvents: a hyphen was read
# as a minus sign ("95-96 °F" became -96 °F), the lowest value of every source was kept even when only one source
# said it, and vapour-pressure and exposure-limit formats were missed.


def _source_strings(payload: Any) -> list[tuple[str, str]]:
    """(source, text) for every string of one heading payload."""
    record = (payload or {}).get("Record") or {}
    references = {item.get("ReferenceNumber"): item for item in record.get("Reference") or []}
    pairs: list[tuple[str, str]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for info in node.get("Information") or []:
                value = info.get("Value") or {}
                source = str((references.get(info.get("ReferenceNumber")) or {}).get("SourceName") or "?")
                for item in value.get("StringWithMarkup") or []:
                    if isinstance(item, dict) and item.get("String"):
                        pairs.append((source, _plain(item["String"])))
                if value.get("Number") is not None:
                    number = value["Number"]
                    number = number[0] if isinstance(number, list) and number else number
                    pairs.append((source, _plain(f"{number} {value.get('Unit') or ''}")))
            for key, child in node.items():
                if key != "Information" and isinstance(child, (dict, list)):
                    walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(record)
    return list(dict.fromkeys(pair for pair in pairs if pair[1]))


def _plain(text: Any) -> str:
    value = str(text)
    for old, new in (("−", "-"), ("–", "-"), ("—", "-"), (" ", " "), ("º", "°"), (" ", " ")):
        value = value.replace(old, new)
    return re.sub(r"\s+", " ", value).strip()


# A hyphen between two numbers is a range ("95-96 °F"), never a minus sign; "+ or - 10 °F" is a tolerance, not a
# temperature; "1,004 °F" is one number.
_TEMPERATURE = re.compile(
    r"(?P<a>(?<![\w.])-?\d+(?:\.\d+)?)(?:\s*°?\s*(?P<ua>[CF])\b)?\s*(?:-|to)\s*(?P<b>-?\d+(?:\.\d+)?)\s*°?\s*(?P<ub>[CF])\b"
    r"|(?P<s>(?<![\w.])-?\d+(?:\.\d+)?)\s*°?\s*(?P<us>[CF])\b",
    re.I,
)
_TOLERANCE = re.compile(r"(?:\+\s*or\s*-|\+/-|±)\s*\d+(?:\.\d+)?", re.I)  # the unit stays for the value before it
_THOUSANDS = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+)(?![\d])")


def _clean_temperature_text(text: str) -> str:
    return _THOUSANDS.sub(lambda m: m.group(1).replace(",", ""), _TOLERANCE.sub(" ", _plain(text)))


def _temperature_values(text: str, kelvin: bool = False) -> list[dict[str, Any]]:
    """Temperatures in one string as [{'c', 'start', 'end'}] (positions in the cleaned text); a range gives both
    ends. Kelvin only when asked."""
    cleaned = _clean_temperature_text(text)
    found: list[dict[str, Any]] = []
    for match in _TEMPERATURE.finditer(cleaned):
        if match.group("s") is not None:
            pairs = [(match.group("s"), match.group("us"))]
        else:
            pairs = [(match.group("a"), match.group("ua") or match.group("ub")), (match.group("b"), match.group("ub"))]
        for value, unit in pairs:
            celsius = float(value) if unit.upper() == "C" else (float(value) - 32.0) * 5.0 / 9.0
            found.append({"c": celsius, "start": match.start(), "end": match.end()})
    if kelvin:
        for match in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s*K\b", cleaned):
            found.append({"c": float(match.group(1)) - 273.15, "start": match.start(), "end": match.end()})
    return found


_CLOSED_CUP = re.compile(r"closed[\s-]*cup|\bc\.\s?c\.|\bcc\b|\btcc\b|tag closed|pensky|\bpmcc\b|\(closed\)|closed tester", re.I)
_OPEN_CUP = re.compile(r"open[\s-]*cup|\bo\.\s?c\.|\boc\b|\bcoc\b|cleveland|\btoc\b|\(open\)|open tester", re.I)
_NONFLAMMABLE_TEXT = re.compile(
    r"\bnon-?flammable\b|\bnot flammable\b|\bnon-?combustible\b|\bnot combustible\b|\bdoes not burn\b|\bwill not burn\b"
    r"|\bnot a flammable\b|^\s*none\b|=\s*none\b|\bno flash\b|^\s*not applicable\b", re.I)
_FLAMMABLE_GAS_TEXT = re.compile(r"\bflammable gas\b|\bNA \(Gas\)", re.I)
_EXPLODES_TEXT = re.compile(r"\bexplodes?\b", re.I)
_BOUND = re.compile(r"\b(?:below|above|less than|greater than|under|over)\b|[<>≤≥]", re.I)
_CLASS_DEFINITION = re.compile(r"\bclass\s+I[ABC]?\b|\bcategory\b", re.I)

# Closed-cup values from these sources may lower a flash point without a second source (standard, curated values).
_CLOSED_CUP_TRUSTED = ("International Chemical Safety Cards", "National Institute for Occupational Safety and Health")


def _cup_label(cleaned: str, found: list[dict[str, Any]], index: int) -> str:
    """The cup a value was measured in: the first cup label after it (up to the next value or the clause's end),
    else the last one before it in its clause ("closed cup: 92 °F"), else the string's only kind of label."""
    item = found[index]
    clause_start = cleaned.rfind(";", 0, item["start"]) + 1
    clause_end = cleaned.find(";", item["end"])
    clause_end = len(cleaned) if clause_end < 0 else clause_end
    following = next((other["start"] for other in found[index + 1:] if other["start"] > item["start"]), clause_end)

    def labels(segment: str) -> list[tuple[int, str]]:
        return sorted([(m.start(), "closed cup") for m in _CLOSED_CUP.finditer(segment)]
                      + [(m.start(), "open cup") for m in _OPEN_CUP.finditer(segment)])

    after, before = labels(cleaned[item["end"]:min(following, clause_end)]), labels(cleaned[clause_start:item["start"]])
    if after or before:
        return after[0][1] if after else before[-1][1]
    kinds = {kind for _, kind in labels(cleaned)}
    return kinds.pop() if len(kinds) == 1 else "unspecified"


def _flash_point_reading(pairs: list[tuple[str, str]], tolerance_c: float = 3.0) -> dict[str, Any]:
    """The flash point: the lowest value a second source confirms within 3 °C, else the median of the sources.
    One value per (source, string, method), a range giving its lower end. Class-definition text is set aside, and
    bounds ("above 200 °F") count only when nothing else exists. With no plain value, text saying the solvent does
    not burn makes it non-flammable (the CHEM21 guide scores that safety 1); a flammable gas or an explosive is named
    as such. Scored on the CHEM21 guide's 62 published flash points: 59 in the right band (54 before the fix).

    A lower closed-cup value then replaces that reading, never a higher one, when ICSC or NIOSH gives it or a second
    source confirms it within 3 °C: open-cup values run high (acetonitrile read 5.6 °C from four open-cup sources
    against the standard 2 °C closed cup). A closed-cup rule that may also raise values picked mislabelled ones."""
    values, closed = [], []
    for source, text in pairs:
        found = _temperature_values(text)
        if not found or (_CLASS_DEFINITION.search(text) and not _BOUND.search(text)):
            continue
        if not _BOUND.search(text):
            cleaned = _clean_temperature_text(text)
            closed += [{"c": item["c"], "source": source} for index, item in enumerate(found)
                       if _cup_label(cleaned, found, index) == "closed cup"]
        by_method: dict[str, list[float]] = {}
        for item in found:
            tail = text[item["end"]: item["end"] + 25]
            if _CLOSED_CUP.search(tail) or (_CLOSED_CUP.search(text) and not _OPEN_CUP.search(text)):
                method = "closed cup"
            elif _OPEN_CUP.search(tail) or (_OPEN_CUP.search(text) and not _CLOSED_CUP.search(text)):
                method = "open cup"
            else:
                method = "unspecified"
            by_method.setdefault(method, []).append(item["c"])
        for method, numbers in by_method.items():
            values.append({"c": min(numbers), "source": source, "bound": bool(_BOUND.search(text))})
    plain = [item for item in values if not item["bound"]]
    texts = [text for _, text in pairs]
    reading: dict[str, Any] = {"value_c": None, "basis": "no value", "values_n": len(plain), "nonflammable": False,
                               "flammable_gas": any(_FLAMMABLE_GAS_TEXT.search(text) for text in texts),
                               "explodes": any(_EXPLODES_TEXT.search(text) for text in texts)}
    if not plain and not reading["flammable_gas"] and any(_NONFLAMMABLE_TEXT.search(text) for text in texts):
        return {**reading, "nonflammable": True, "basis": "text says it does not burn"}
    pool = plain or values
    if not pool:
        return reading
    confirmed = lambda item: any(  # noqa: E731
        other["source"] != item["source"] and abs(other["c"] - item["c"]) <= tolerance_c for other in pool)
    base = next((item for item in sorted(pool, key=lambda entry: entry["c"]) if confirmed(item)), None)
    if base is not None:
        reading = {**reading, "value_c": base["c"], "basis": "lowest value a second source confirms within 3 °C"}
    else:
        basis = "single value" if len(pool) == 1 else "median of the sources (no two agree within 3 °C)"
        reading = {**reading, "value_c": _median([item["c"] for item in pool]),
                   "basis": basis + ("" if plain else ", from a bound")}
    cup = next((item for item in sorted(closed, key=lambda entry: entry["c"])
                if any(name in item["source"] for name in _CLOSED_CUP_TRUSTED) or confirmed(item)), None)
    if plain and cup is not None and cup["c"] < reading["value_c"]:
        reading = {**reading, "value_c": cup["c"], "basis": f"closed cup ({cup['source']}), below the other sources"}
    return reading


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0


def _autoignition_reading(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """The lowest autoignition temperature a source states (the conservative choice) and the sources' spread."""
    values = [item["c"] for _, text in pairs if not _BOUND.search(text) for item in _temperature_values(text)]
    if not values:
        return {"value_c": None, "spread_c": None}
    return {"value_c": min(values), "spread_c": max(values) - min(values)}


_PRESSURE_UNITS = {"mmhg": 0.133322, "torr": 0.133322, "kpa": 1.0, "hpa": 0.1, "mpa": 1000.0, "pa": 0.001,
                   "atm": 101.325, "mbar": 0.1, "bar": 100.0, "psi": 6.894757}
_PRESSURE_NUMBER = (r"(?P<m>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
                    r"(?:\s*[xX×]\s*10\s*(?P<e>[-+]?\s*\d+)|\s*[eE](?P<e2>[-+]?\d+))?")
_PRESSURE = re.compile(_PRESSURE_NUMBER + r"\s*\[?\s*(?P<u>mm\s*hg|torr|kpa|hpa|mpa|mbar|pa|atm|bar|psi)\b\s*\]?", re.I)
_PRESSURE_ICSC = re.compile(
    r"vapou?r pressure,?\s*(?P<u>mm\s*hg|kpa|hpa|mbar|pa|atm|bar)\s*at\s*(?P<t>-?\d+(?:\.\d+)?)\s*°?\s*C\s*:\s*"
    r"(?P<v>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)", re.I)


def _pressure_factor(unit: str) -> float:
    unit = re.sub(r"\s+", "", unit.casefold())
    return _PRESSURE_UNITS["mmhg" if "hg" in unit else unit]


def _vapor_pressure_reading(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """The vapour pressure whose stated temperature is nearest 25 °C, within 15-35 °C; else a value with no stated
    temperature (PubChem's bare "[mmHg]" values are room-temperature ones); else the value measured nearest 25 °C.
    Reads "mm Hg", "[mmHg]", 4.9X10-2 and ICSC's "kPa at 20 °C: 2.3"."""
    values = []
    for _, text in pairs:
        icsc = list(_PRESSURE_ICSC.finditer(text))
        for match in icsc:
            values.append({"kpa": float(match.group("v").replace(",", "")) * _pressure_factor(match.group("u")),
                           "t": float(match.group("t"))})
        if icsc:
            continue
        for clause in text.split(";"):
            for match in _PRESSURE.finditer(clause):
                number = float(match.group("m").replace(",", ""))
                exponent = match.group("e") or match.group("e2")
                if exponent is not None:
                    number *= 10.0 ** int(exponent.replace(" ", ""))
                temperatures = _temperature_values(clause[match.end(): match.end() + 40], kelvin=True)
                values.append({"kpa": number * _pressure_factor(match.group("u")),
                                "t": temperatures[0]["c"] if temperatures else None})
    near = [item for item in values if item["t"] is not None and 15.0 <= item["t"] <= 35.0]
    unstated = [item for item in values if item["t"] is None]
    stated = [item for item in values if item["t"] is not None]
    if near:
        best, basis = min(near, key=lambda item: (abs(item["t"] - 25.0), item["kpa"])), "value nearest 25 °C"
    elif unstated:
        best, basis = unstated[0], "temperature not stated"
    elif stated:
        best = min(stated, key=lambda item: abs(item["t"] - 25.0))
        basis = "no value within 15-35 °C; the value measured nearest 25 °C"
    else:
        return {"kpa": None, "t": None, "basis": "no value"}
    return {"kpa": best["kpa"], "t": best["t"], "basis": basis}


_LIMIT_STATEMENT = re.compile(r"recommended exposure limit|permissible exposure limit|\bREL\b|\bPEL\b|time[- ]weighted"
                              r"|short[- ]term|ceiling|\bTWA\b|\bSTEL\b", re.I)
_LIMIT_NOT_A_LIMIT = re.compile(r"\bvacated\b|\bquestioned\b|\bproposed\b|\bwithdrawn\b|\brescinded\b", re.I)
_LIMIT_KINDS = (("TWA", r"time[- ]weighted|\btwa\b"), ("STEL", r"short[- ]term|\bstel\b"),
                ("ceiling", r"ceiling|\bpeak\b|\bc\s+\d"))


def _exposure_limits(pairs: list[tuple[str, str]], authority: str) -> list[dict[str, Any]]:
    """Every current limit an authority states, one per kind: the time-weighted average first, then the short-term
    limit and the ceiling. Vacated or proposed limits and notes without a value are left out."""
    found: dict[str, dict[str, Any]] = {}
    for _, text in pairs:
        if _LIMIT_NOT_A_LIMIT.search(text) or not _LIMIT_STATEMENT.search(text):
            continue
        ppm = re.search(r"(\d+(?:\.\d+)?)\s*ppm\b", text, re.I)
        mass = re.search(r"(\d+(?:\.\d+)?)\s*mg/(?:cu\s*m|m(?:3|³))\b", text, re.I)
        if ppm is None and mass is None:
            continue
        lowered = text.casefold()
        marks = sorted((match.start(), kind) for kind, pattern in _LIMIT_KINDS
                       for match in [re.search(pattern, lowered)] if match)
        kind = marks[0][1] if marks else "TWA"
        if kind in found:
            continue
        hours = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|\s)?(?:hr|hour)\b", text, re.I)
        minutes = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|\s)?min(?:ute)?s?\b", text, re.I)
        span = (f"{hours.group(1)}-hour " if hours and kind == "TWA"
                else f"{minutes.group(1)}-minute " if minutes and kind != "TWA" else "")
        found[kind] = {
            "authority": authority,
            "ppm": _number(ppm.group(1)) if ppm else None,
            "mg_m3": _number(mass.group(1)) if mass else None,
            "basis": span + kind,
            "skin": bool(re.search(r"[,.;(\[]\s*skin\b|skin designation|skin notation|\bsk\b", text, re.I)),
            "reported_text": text[:300],
        }
    return [found[kind] for kind in ("TWA", "STEL", "ceiling") if kind in found]


def _toxicity_values(pairs: list[tuple[str, str]], kind: str, keep: int = 5) -> list[str]:
    """The LD50 or LC50 strings, the most-used route and species first (oral, then dermal, then inhalation; rat, then
    mouse, then rabbit), at most `keep`."""
    strings = list(dict.fromkeys(text for _, text in pairs if kind in text.upper()))

    def rank(text: str) -> tuple[int, int]:
        lowered = text.casefold()
        route = (0 if "oral" in lowered else 1 if "dermal" in lowered or "skin" in lowered
                 else 2 if "inhal" in lowered else 3)
        species = 0 if "rat" in lowered else 1 if "mouse" in lowered else 2 if "rabbit" in lowered else 3
        return route, species

    return sorted(strings, key=rank)[:keep]


# --- GHS hazard statements. PubChem lists every source's classification; DISSOLVE's basis is the EU harmonized
# classification (CLP Annex VI) plus the ECHA C&L notifications that at least 25% of notifiers give. An EU entry
# PubChem attaches that is another substance (a "reaction mass of", a mixture, "... containing ...", a phlegmatised
# grade) is left out: isopropanol gained aquatic-toxicity codes and butane carcinogenicity from such entries. The
# signal word and pictograms follow from the statements kept, not from every line of the sources.
_GHS_CODE = re.compile(r"\bH[2-4]\d{2}")
_GHS_SHARE = re.compile(r"\(\s*>?\s*~?\s*(\d+(?:\.\d+)?)\s*%")
_ECHA_SHARE_THRESHOLD = 25.0
_GHS_FALLBACK_ORDER = ("Hazardous Chemical Information System (HCIS), Safe Work Australia",
                       "Hazardous Substances Data Bank (HSDB)", "NITE-CMC")
_OTHER_SUBSTANCE_ENTRY = re.compile(r"reaction mass|\bmixture\b|\bcontaining\b|phlegmati[sz]ed|\bdesensiti[sz]ed\b", re.I)
_GHS_SEVERE = frozenset({"H340", "H350", "H360", "H300", "H310", "H330", "H314", "H341", "H351", "H361", "H370",
                         "H372", "H301", "H311", "H331", "H400", "H410", "H420"})
_PICTOGRAM_CODES = {
    "Explosive": {"H200", "H201", "H202", "H203", "H204", "H205", "H240", "H241"},
    "Flammable": {"H220", "H222", "H223", "H224", "H225", "H226", "H228", "H241", "H242", "H250", "H251", "H252",
                  "H260", "H261"},
    "Oxidizer": {"H270", "H271", "H272"},
    "Compressed Gas": {"H280", "H281"},
    "Corrosive": {"H290", "H314", "H318"},
    "Acute Toxic": {"H300", "H301", "H310", "H311", "H330", "H331"},
    "Health Hazard": {"H304", "H334", "H340", "H341", "H350", "H351", "H360", "H361", "H370", "H371", "H372", "H373"},
    "Environmental Hazard": {"H400", "H410", "H411"},
}


def _is_eu_harmonized(source: str) -> bool:
    return source.startswith("Regulation (EC) No 1272/2008")


def _is_echa_notified(source: str) -> bool:
    return "European Chemicals Agency" in source


def _signal_word(statements: Sequence[str]) -> Optional[str]:
    """The strongest signal word in brackets after these hazard statements."""
    words = {match.group(1) for text in statements for match in [re.search(r"\[(Danger|Warning)\b", text)] if match}
    return "Danger" if "Danger" in words else "Warning" if "Warning" in words else None


def _pictograms_for(codes: set[str]) -> list[str]:
    """The CLP pictograms the kept statements carry, with the precedence rules: no exclamation mark beside a skull,
    nor for irritation beside a corrosion pictogram or respiratory sensitisation."""
    names = [name for name, group in _PICTOGRAM_CODES.items() if codes & group]
    irritant = bool(codes & {"H302", "H312", "H332", "H335", "H336", "H420"}) or (
        bool(codes & {"H315", "H317", "H319"}) and "Corrosive" not in names and "H334" not in codes)
    if irritant and "Acute Toxic" not in names:
        names.append("Irritant")
    return names


def _compose_ghs(payload: Any) -> dict[str, Any]:
    """The hazard statements, signal word and pictograms DISSOLVE serves, with every source's line kept as
    provenance and severe codes outside the basis surfaced."""
    record = (payload or {}).get("Record") or {}
    references = {item.get("ReferenceNumber"): item for item in record.get("Reference") or []}
    lines: list[tuple[str, str, list[str], Optional[float]]] = []
    skipped_entries: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("TOCHeading") == "GHS Classification":
                for info in node.get("Information") or []:
                    if info.get("Name") != "GHS Hazard Statements":
                        continue
                    reference = references.get(info.get("ReferenceNumber")) or {}
                    source = str(reference.get("SourceName") or "?")
                    if _is_eu_harmonized(source) and _OTHER_SUBSTANCE_ENTRY.search(str(reference.get("Name") or "")):
                        skipped_entries.append({"entry": reference.get("SourceID"), "name": reference.get("Name")})
                        continue
                    for text in _strings(info.get("Value") or {}):
                        codes = sorted(set(_GHS_CODE.findall(text)))
                        if codes:
                            share = _GHS_SHARE.search(text)
                            lines.append((source, text, codes, float(share.group(1)) if share else None))
            for child in node.values():
                if isinstance(child, (dict, list)):
                    walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(record)
    harmonized = {code for source, _, codes, _ in lines if _is_eu_harmonized(source) for code in codes}
    notified: dict[str, float] = {}
    for source, _, codes, share in lines:
        if _is_echa_notified(source):
            for code in codes:
                notified[code] = max(notified.get(code, 0.0), 100.0 if share is None else share)
    if harmonized or notified:
        basis = "clp_echa"
        basis_codes = harmonized | {code for code, share in notified.items() if share >= _ECHA_SHARE_THRESHOLD}
        basis_sources = {source for source, *_ in lines if _is_eu_harmonized(source) or _is_echa_notified(source)}
    else:
        basis, basis_codes, basis_sources = "none", set(), set()
        others = sorted({source for source, *_ in lines},
                        key=lambda name: (-sum(1 for line in lines if line[0] == name), name))
        for fallback in [*_GHS_FALLBACK_ORDER, *[name for name in others if name not in _GHS_FALLBACK_ORDER]]:
            found = {code for source, _, codes, _ in lines if source == fallback for code in codes}
            if found:
                basis, basis_codes, basis_sources = fallback, found, {fallback}
                break

    def text_for(code: str) -> Optional[str]:
        for source, text, codes, _ in lines:
            if _is_eu_harmonized(source) and code in codes:
                return text
        shares = [(100.0 if share is None else share, text) for source, text, codes, share in lines
                  if _is_echa_notified(source) and code in codes]
        if shares:
            return max(shares)[1]
        return next((text for source, text, codes, _ in lines if source in basis_sources and code in codes), None)

    statements = list(dict.fromkeys(text for text in (text_for(code) for code in sorted(basis_codes)) if text))
    all_codes = {code for _, _, codes, _ in lines for code in codes}
    return {
        "signal_word": _signal_word(statements),
        "pictograms": _pictograms_for(set(basis_codes)),
        "hazard_statements": statements,
        "basis": basis if lines else "none",
        "basis_codes": sorted(basis_codes),
        "nonbasis_severe": [
            {"code": code, "sources": sorted({source for source, _, codes, _ in lines if code in codes}),
             "echa_share_pct": notified.get(code)}
            for code in sorted((all_codes - basis_codes) & _GHS_SEVERE)
        ],
        "skipped_other_substance_entries": skipped_entries,
        "provenance": [
            {"source_name": source, "line_text": text, "codes": codes, "share_pct": share,
             "in_basis": basis != "none" and bool(set(codes) & basis_codes) and source in basis_sources}
            for source, text, codes, share in lines
        ],
    }


def _pubchem_fields(payloads: Mapping[str, Any]) -> dict[str, Any]:
    """Every field DISSOLVE takes from the PubChem headings of one compound, live or for the snapshot."""
    flash = _flash_point_reading(_source_strings(payloads.get("Flash Point")))
    autoignition = _autoignition_reading(_source_strings(payloads.get("Autoignition Temperature")))
    vapor = _vapor_pressure_reading(_source_strings(payloads.get("Vapor Pressure")))
    toxicity = _source_strings(payloads.get("Non-Human Toxicity Values"))
    ghs = _compose_ghs(payloads.get("GHS Classification"))
    return {
        "flash_point_c": flash["value_c"],
        "flash_point_basis": flash["basis"],
        "nonflammable": flash["nonflammable"],
        "flammable_gas": flash["flammable_gas"],
        "explodes": flash["explodes"],
        "autoignition_c": autoignition["value_c"],
        "autoignition_spread_c": autoignition["spread_c"],
        "vapor_pressure_kpa": vapor["kpa"],
        "vapor_pressure_temp_c": vapor["t"],
        "vapor_pressure_basis": vapor["basis"],
        "ghs": {key: ghs[key] for key in ("signal_word", "pictograms", "hazard_statements")},
        "ghs_composition": ghs,
        "ld50_values": _toxicity_values(toxicity, "LD50"),
        "lc50_values": _toxicity_values(toxicity, "LC50"),
        "biodegradation": [text for _, text in _source_strings(payloads.get("Environmental Biodegradation"))][:5],
        "occupational_exposure_limits": [
            *_exposure_limits(_source_strings(payloads.get("NIOSH Recommendations")), "NIOSH REL"),
            *_exposure_limits(_source_strings(payloads.get("OSHA Standards")), "OSHA PEL"),
        ],
    }


@lru_cache(maxsize=512)
def _pubchem(cid: int) -> dict[str, Any]:
    with ThreadPoolExecutor(max_workers=4) as pool:
        payloads = dict(zip(_HEADINGS, pool.map(lambda name: _heading(cid, name), _HEADINGS)))
    heading_errors = {
        name: dict(payload[_HEADING_ERROR_KEY])
        for name, payload in payloads.items()
        if isinstance(payload, dict)
        and isinstance(payload.get(_HEADING_ERROR_KEY), dict)
    }
    fields = _pubchem_fields({name: ({} if name in heading_errors else payload) for name, payload in payloads.items()})
    fields.pop("ghs_composition", None)
    return {
        **fields,
        "failed_headings": [
            name for name, payload in payloads.items()
            if not payload or name in heading_errors
        ],
        "heading_errors": heading_errors,
    }
