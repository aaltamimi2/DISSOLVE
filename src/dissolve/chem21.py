"""Score a solvent for safety, health and environment by the CHEM21 selection guide."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from .pubchem_readers import _GHS_CODE, _key, _number

_CHEM21_RECIPE = "Prat2016_CHEM21_GreenChem_18_288"
_CHEM21_RESISTIVITY_THRESHOLD_OHM_M = 1.0e8
_CHEM21_PAYLOAD_KEYS = (
    "chem21_safety_score",
    "chem21_health_score",
    "chem21_environment_score",
    "chem21_default_ranking",
    "chem21_safety_band",
    "chem21_recipe",
    "chem21_inputs",
    "chem21_adjustments",
    "chem21_unavailable_reason",
    "chem21_ghs_source",
    "chem21_admission_signal_word",
    "chem21_snapshot_signal_word",
    "chem21_signal_word_agreement",
)
_CHEM21_HEALTH_TABLE: tuple[tuple[int, frozenset[str]], ...] = (
    (9, frozenset({"H340", "H350", "H360", "H300", "H310", "H330"})),
    (7, frozenset({"H314"})),
    (6, frozenset({
        "H341", "H351", "H361", "H370", "H372", "H301", "H311", "H331",
    })),
    (4, frozenset({"H334", "H318"})),
    (2, frozenset({
        "H304", "H371", "H373", "H302", "H312", "H332", "H336", "EUH070",
        "H315", "H317", "H319", "H335", "EUH066",
    })),
)
_CHEM21_HEALTH_TRIGGER = frozenset({
    code for _, codes in _CHEM21_HEALTH_TABLE for code in codes
})


def _chem21_is_water(solvent: str, cas_number: Optional[str] = None) -> bool:
    key = _key(solvent)
    cas = str(cas_number or "").strip()
    return key in {"water", "h2o"} or cas == "7732-18-5"


def _chem21_parse_codes(statements: Sequence[Any]) -> list[str]:
    found: set[str] = set()
    for item in statements or []:
        text = str(item)
        found.update(_GHS_CODE.findall(text))
        for token in ("EUH070", "EUH066", "EUH019"):
            if token in text:
                found.add(token)
    return sorted(found)


def _chem21_safety_basic(flash_c: float) -> int:
    if flash_c < -20.0:
        return 7
    if flash_c < 0.0:
        return 5
    if flash_c < 24.0:
        return 4
    if flash_c <= 60.0:
        return 3
    return 1


def _chem21_band(score: Optional[int]) -> Optional[str]:
    if score is None:
        return None
    if score <= 3:
        return "green"
    if score <= 6:
        return "yellow"
    return "red"


def _chem21_health_base(codes: set[str]) -> Optional[int]:
    present = codes & _CHEM21_HEALTH_TRIGGER
    if not present:
        return None
    return max(
        figure
        for figure, group in _CHEM21_HEALTH_TABLE
        if present & group
    )


def _chem21_environment_bp(bp_c: float) -> int:
    if bp_c < 50.0 or bp_c > 200.0:
        return 7
    if 70.0 <= bp_c <= 139.0:
        return 3
    return 5


def _chem21_ranking(
    safety_score: Optional[int],
    health_score: int,
    environment_score: int,
) -> tuple[Optional[str], Optional[str]]:
    if safety_score is None:
        return None, "safety_score_missing"
    scores = (safety_score, health_score, environment_score)
    if any(item >= 8 for item in scores):
        return "hazardous", None
    if sum(1 for item in scores if 7 <= item <= 10) >= 2:
        return "hazardous", None
    if 7 in scores:
        return "problematic", None
    if sum(1 for item in scores if 4 <= item <= 6) >= 2:
        return "problematic", None
    return "recommended", None


_CHEM21_BAND_ORDINAL = {"recommended": 0, "problematic": 1, "hazardous": 2}


def _chem21_worst(payload: Mapping[str, Any]) -> Optional[int]:
    safety_score = payload.get("chem21_safety_score")
    if safety_score is None:
        return None
    s = int(safety_score)
    h = int(payload["chem21_health_score"])
    e = int(payload["chem21_environment_score"])
    ranking, _reason = _chem21_ranking(s, h, e)
    if ranking is None:
        return None
    return 10 * _CHEM21_BAND_ORDINAL[ranking] + max(s, h, e)


def _signal_words_agree(admission: Optional[str], snapshot: Optional[str]) -> Optional[bool]:
    return None if admission is None or snapshot is None else admission.casefold() == snapshot.casefold()


def _chem21_score_from_inputs(solvent: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
    statements = list(inputs.get("statements") or [])
    codes = set(_chem21_parse_codes(statements))
    bp = _number(inputs.get("boiling_point_c"))
    flash = _number(inputs.get("flash_point_c"))
    ait = _number(inputs.get("autoignition_c"))
    cas = str(inputs.get("cas_number") or "") or None
    resistivity = _number(inputs.get("resistivity_ohm_m"))
    admission_n = inputs.get("n_ghs_statements")
    try:
        admission_n_int = int(admission_n) if admission_n is not None else None
    except (TypeError, ValueError):
        admission_n_int = None
    v2_schema = inputs.get("ghs_basis") is not None
    truncated = (not v2_schema) and (
        len(statements) >= 6
        or (admission_n_int is not None and admission_n_int > len(statements))
    )
    water = _chem21_is_water(solvent, cas)
    # The guide adds a Safety point for peroxide formers by the EU code EUH019. PubChem never carries EUH codes, so
    # the flag comes from the peroxide-former table's EU harmonized entries; an ether listed only by the lab lists
    # is "not assessed", not a point.
    euh019 = "EUH019" in codes or bool(inputs.get("euh019"))
    h420 = "H420" in codes
    # A solvent that does not burn has no flash point; the guide scores that Safety 1 (water, dichloromethane).
    nonflammable = flash is None and bool(inputs.get("nonflammable"))
    # The guide gives a solvent without health or environmental hazard statements its real score only when it is
    # fully REACH registered (tested); otherwise the untested default of 5. None means the status is not known.
    reach = inputs.get("reach_registered")
    registered = reach is True
    unavailable = inputs.get("unavailable_reason")
    if unavailable is None and flash is None and not nonflammable:
        unavailable = "flash_point_missing"

    safety_score = None
    ait_applied = euh019_applied = resistivity_applied = False
    if flash is not None or nonflammable:
        ait_applied = ait is not None and ait < 200.0
        euh019_applied = euh019
        resistivity_applied = resistivity is not None and resistivity > _CHEM21_RESISTIVITY_THRESHOLD_OHM_M
        safety_score = min(10, (
            (1 if nonflammable else _chem21_safety_basic(flash)) + ait_applied + euh019_applied + resistivity_applied
        ))

    no_statement_score = 1 if registered else 5
    health_bp_applied = not water and bp is not None and bp < 85.0
    environment_codes = codes & {"H400", "H410", "H411", "H412", "H413", "H420"}
    env_default = not water and not registered and not environment_codes
    env_bp_applied = not water and bp is not None
    if water:
        health = environment = 1
    else:
        health = min(10, (_chem21_health_base(codes) or no_statement_score) + health_bp_applied)
        environment = max(
            10 if h420 else 0,
            7 if environment_codes & {"H400", "H410", "H411"} else 0,
            5 if environment_codes & {"H412", "H413"} else 0,
            _chem21_environment_bp(bp) if env_bp_applied else 0,
            5 if env_default else 0,
        ) or 5

    ranking, ranking_reason = _chem21_ranking(safety_score, health, environment)
    if ranking_reason and unavailable is None:
        unavailable = ranking_reason
    admission_signal = str(inputs.get("admission_signal_word") or "").strip() or None
    snapshot_signal = str(inputs.get("snapshot_signal_word") or "").strip() or None
    return {
        "chem21_safety_score": safety_score,
        "chem21_health_score": health,
        "chem21_environment_score": environment,
        "chem21_default_ranking": ranking,
        "chem21_safety_band": _chem21_band(safety_score),
        "chem21_recipe": _CHEM21_RECIPE,
        "chem21_inputs": {
            "boiling_point_c": bp,
            "flash_point_c": flash,
            "autoignition_c": ait,
            "h_codes": sorted(codes),
            "euh019": euh019,
            "h420": h420,
            "statements_n": len(statements),
            "statements_truncated": truncated,
            "reach_registration": "registered" if registered else "not registered" if reach is False else "unknown",
            "nonflammable": nonflammable,
            "nonflammable_basis": inputs.get("nonflammable_basis") if nonflammable else None,
            "peroxide_class": inputs.get("peroxide_class"),
            "resistivity_ohm_m": resistivity,
            "decomposition_energy_j_g": None,
            "ghs_basis": inputs.get("ghs_basis"),
            "nonbasis_severe": list(inputs.get("ghs_nonbasis_severe") or []),
        },
        "chem21_adjustments": {
            "ait_adjustment_applied": ait_applied,
            "euh019_adjustment_applied": euh019_applied,
            "peroxide_point": (
                "applied (EU EUH019)" if euh019_applied
                else "not assessed (listed as a peroxide former, no EU classification)"
                if str(inputs.get("peroxide_class") or "") in {"A", "B", "C", "D", "disputed"} else "none"
            ),
            "resistivity_adjustment_applied": resistivity_applied,
            "decomposition_override": "not_assessed",
            "health_bp_below_85_applied": health_bp_applied,
            "environment_default_for_unknown_reach": env_default,
            "environment_bp_applied": env_bp_applied,
        },
        "chem21_unavailable_reason": unavailable,
        "chem21_ghs_source": "pubchem_safety_snapshot",
        "chem21_admission_signal_word": admission_signal,
        "chem21_snapshot_signal_word": snapshot_signal,
        "chem21_signal_word_agreement": _signal_words_agree(admission_signal, snapshot_signal),
    }
