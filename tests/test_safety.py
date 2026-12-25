"""Safety tests."""
from __future__ import annotations

import copy
import hashlib
import inspect
import io
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb
import pytest
import standin_tea
from guards import block_network, block_processes
from guards import forbid_live_tea as _forbid_live
from rich.console import Console
from tool_roster import EXPECTED_REGISTRY_NAMES

from dissolve import thermodynamics as thermo
from dissolve import agent, chem21, green_screens, pubchem_readers, safety, separation, tea
from dissolve.agent import PUBCHEM, source_basis_for, tool_schemas
from dissolve.cli import CliApp
from dissolve.contracts import parse_tool_result
from dissolve.doctor import (
    PUBLISHED_HAZARD_METHODS_COPY,
    doctor_report,
    format_published_hazard_methods_copy,
    published_hazard_methods_doctor_check,
)
from dissolve.session import bind_tool_session, new_session, store_handle


tea_engine = standin_tea.tea_engine  # every test here runs with it: TEA works, and only a planned simulation starts


@pytest.fixture(autouse=True)
def _nothing_live(monkeypatch):
    """No test here starts a process (live TEA runs in one) or reaches the network, not even unnoticed."""
    monkeypatch.delenv("DISSOLVE_TEA_PYTHON", raising=False)  # the doctor would probe a live engine named by these
    monkeypatch.delenv("DISSOLVE_PLASTICS_PATH", raising=False)
    commands, hosts = block_processes(monkeypatch), block_network(monkeypatch)
    yield
    assert commands == [] and hosts == []


# --- from test_chem21_she.py: CHEM21 SH&E scorer and G-score-alternative rerank (spec v2).
_GREEN_IDENT_QUERY = dict(
    feed_polymers=["LDPE", "PP"], target_polymer="LDPE", limit=3,
)


# Re-pinned 2026-09-26: screens now count a solvent left out for a retained polymer without a stored value
# (excluded_for_missing_retained_value); nothing else in the payload moved, and default and explicit still agree.
# Re-pinned 2026-10-15 (explore branch): results that echo require_atmospheric now also carry pressure_basis;
# nothing else moved (checked field by field against 8c6fddcc).
# Re-pinned 2026-12-01: six more grid solvents have G-scores (DMMP's corrected CAS, five reviewed source rows). Only
# four counts moved: missing G-score 20 -> 14, below the G floor 416 -> 419, boiling point 44 -> 45, eligible
# 320 -> 322; the ranked candidates are unchanged (checked field by field against ac461bac).
_GREEN_IDENT_SHA256 = (
    "67ee8cf54cffe213b611d3de308c3e93586678040d057a267a8a76582eab2ce6"
)


_GAP_FLASH_4 = (398, 6568, 7762, 7964)


_GAP_FLASH_5 = (12021,)


_PAYLOAD_KEYS = chem21._CHEM21_PAYLOAD_KEYS


def _inputs(**fields):
    base = {
        "boiling_point_c": 100.0,
        "flash_point_c": None,
        "autoignition_c": None,
        "statements": [],
        "cas_number": None,
        "admission_signal_word": None,
        "snapshot_signal_word": None,
        "n_ghs_statements": None,
        "resistivity_ohm_m": None,
    }
    base.update(fields)
    return base


def test_recipe_water_is_one_and_recommended():
    out = safety.score_chem21_she("water", inputs=_inputs(
        flash_point_c=100.0, boiling_point_c=100.0, cas_number="7732-18-5",
    ))
    assert out["chem21_safety_score"] == 1
    assert out["chem21_health_score"] == 1
    assert out["chem21_environment_score"] == 1
    assert out["chem21_default_ranking"] == "recommended"
    for key in _PAYLOAD_KEYS:
        assert key in out


@pytest.mark.parametrize("boiling_point_c, expected", [
    (49.9, 7), (50.0, 5), (69.9, 5), (70.0, 3), (139.0, 3), (139.1, 5), (200.0, 5), (200.1, 7)])
def test_environment_score_follows_the_boiling_point_bands_of_the_guide(boiling_point_c, expected):
    out = safety.score_chem21_she("a solvent", inputs=_inputs(
        boiling_point_c=boiling_point_c, flash_point_c=30.0, reach_registered=True))  # tested, no hazard found
    assert out["chem21_environment_score"] == expected


def test_recipe_diethyl_ether_is_ten_when_extras_supplied():
    out = safety.score_chem21_she("diethyl ether", inputs=_inputs(
        flash_point_c=-45.0,
        autoignition_c=160.0,
        resistivity_ohm_m=3.0e11,
        statements=["EUH019 May form explosive peroxides."],
        boiling_point_c=34.6,
        cas_number="60-29-7",
    ))
    assert out["chem21_safety_score"] == 10
    assert out["chem21_adjustments"]["ait_adjustment_applied"] is True
    assert out["chem21_adjustments"]["euh019_adjustment_applied"] is True
    assert out["chem21_adjustments"]["resistivity_adjustment_applied"] is True
    assert out["chem21_adjustments"]["decomposition_override"] == "not_assessed"


def test_recipe_acetone_safety_five_default_problematic():
    out = safety.score_chem21_she("acetone", inputs=_inputs(
        flash_point_c=-20.0,
        boiling_point_c=56.05,
        autoignition_c=465.0,
        statements=["H319 Causes serious eye irritation."],
        cas_number="67-64-1",
    ))
    assert out["chem21_safety_score"] == 5
    assert out["chem21_health_score"] == 3
    assert out["chem21_default_ranking"] == "problematic"


def test_recipe_benzene_safety_six_health_ten():
    out = safety.score_chem21_she("benzene", inputs=_inputs(
        flash_point_c=-11.0,
        boiling_point_c=80.1,
        resistivity_ohm_m=1.0e11,
        statements=["H340", "H350"],
        cas_number="71-43-2",
    ))
    assert out["chem21_safety_score"] == 6
    assert out["chem21_health_score"] == 10
    assert out["chem21_default_ranking"] == "hazardous"


def test_recipe_dmf_safety_three_health_nine():
    out = safety.score_chem21_she("DMF", inputs=_inputs(
        flash_point_c=58.0,
        boiling_point_c=153.0,
        statements=["H360 May damage fertility or the unborn child."],
        cas_number="68-12-2",
    ))
    assert out["chem21_safety_score"] == 3
    assert out["chem21_health_score"] == 9
    assert out["chem21_adjustments"]["health_bp_below_85_applied"] is False
    assert out["chem21_default_ranking"] == "hazardous"


def test_recipe_n_butyl_acetate_safety_four():
    out = safety.score_chem21_she("n-butyl acetate", inputs=_inputs(
        flash_point_c=22.0,
        boiling_point_c=126.1,
        cas_number="123-86-4",
    ))
    assert out["chem21_safety_score"] == 4


def test_dcm_missing_flash_is_null_not_one():
    out = safety.score_chem21_she("DCM", inputs=_inputs(
        flash_point_c=None, boiling_point_c=39.6, cas_number="75-09-2",
    ))
    assert out["chem21_safety_score"] is None
    assert out["chem21_unavailable_reason"] == "flash_point_missing"
    assert out["chem21_default_ranking"] is None


def test_nitromethane_excluded_decomposition_not_in_v1():
    out = safety.score_chem21_she("nitromethane")
    assert out["chem21_adjustments"]["decomposition_override"] == "not_assessed"
    assert out.get("chem21_safety_score") != "hard-coded-10"


def test_health_bp_bump_applied_at_most_once():
    default = safety.score_chem21_she("unknown-solvent", inputs=_inputs(
        flash_point_c=80.0, boiling_point_c=70.0, statements=[],
    ))
    assert default["chem21_health_score"] == 6
    assert default["chem21_adjustments"]["health_bp_below_85_applied"] is True
    h3xx = safety.score_chem21_she("unknown-solvent", inputs=_inputs(
        flash_point_c=80.0, boiling_point_c=70.0, statements=["H319"],
    ))
    assert h3xx["chem21_health_score"] == 3
    missing_bp = safety.score_chem21_she("unknown-solvent", inputs=_inputs(
        flash_point_c=80.0, boiling_point_c=None, statements=[],
    ))
    assert missing_bp["chem21_health_score"] == 5


def test_snapshot_data_gap_payload_has_every_key():
    out = safety.score_chem21_she("toluene")
    for key in _PAYLOAD_KEYS:
        assert key in out
    if out["chem21_safety_score"] is None:
        assert out["chem21_unavailable_reason"] == "flash_point_missing"
    else:
        assert 1 <= out["chem21_safety_score"] <= 10
        assert out["chem21_safety_score"] == chem21._chem21_safety_basic(
            out["chem21_inputs"]["flash_point_c"]
        ) + int(out["chem21_adjustments"]["ait_adjustment_applied"]) + int(
            out["chem21_adjustments"]["euh019_adjustment_applied"]
        ) + int(out["chem21_adjustments"]["resistivity_adjustment_applied"])
    assert out["chem21_ghs_source"] == "pubchem_safety_snapshot"
    assert out["chem21_inputs"]["reach_registration"] == "registered"  # from ECHA CHEM (eu_classification.v2.json)
    assert out["chem21_inputs"]["resistivity_ohm_m"] is None


def test_g_score_and_chem21_are_not_aliases():
    profile = safety.build_safety_profile("toluene", include_pubchem=True)
    assert "g_score" in (profile.get("gscore") or {}) or profile.get("gscore")
    g_value = (profile.get("gscore") or {}).get("g_score")
    chem21 = profile["chem21_safety_score"]
    assert "chem21_safety_score" in profile
    assert chem21 != g_value
    assert profile.get("g_score") is None or profile["g_score"] == g_value
    assert "chem21_g_score" not in profile
    assert profile["chem21_recipe"] == "Prat2016_CHEM21_GreenChem_18_288"


def test_signal_word_disagreement_still_scores():
    # Mesitylene: the solvent table says Warning, the snapshot's EU classification Danger. (The xylenes agree since
    # the snapshot's statements follow each solvent's own EU classification.)
    out = safety.score_chem21_she("1,3,5-trimethylbenzene")
    assert out["chem21_signal_word_agreement"] is False
    out = safety.score_chem21_she("1-butanol")
    assert out["chem21_signal_word_agreement"] is True
    assert out["chem21_safety_score"] is None or 1 <= out["chem21_safety_score"] <= 10


def test_r1_gap_cids_use_repaired_ladder():
    for cid in _GAP_FLASH_4:
        pub = safety._snapshot_pubchem(cid)
        flash = float(pub["flash_point_c"])
        assert 23.8 < flash < 24.0
        out = safety.score_chem21_she(f"cid-{cid}", inputs=_inputs(flash_point_c=flash))
        assert out["chem21_safety_score"] == 4
    for cid in _GAP_FLASH_5:
        # Dimethyl carbonate. v2 kept CAMEO's lone "31 °F" (-0.56 °C, Safety 5); v3 takes the lowest value a second
        # source confirms, 18 °C (HSDB and ICSC), whose Safety 4 is the published CHEM21 guide's.
        pub = safety._snapshot_pubchem(cid)
        flash = float(pub["flash_point_c"])
        assert 17.5 < flash < 18.5
        out = safety.score_chem21_she(f"cid-{cid}", inputs=_inputs(flash_point_c=flash))
        assert out["chem21_safety_score"] == 4
    out = safety.score_chem21_she("cid-12021", inputs=_inputs(flash_point_c=-0.56))
    assert out["chem21_safety_score"] == 5


@pytest.mark.parametrize(
    ("flash", "basic"),
    [
        (-20.0, 5),
        (-20.01, 7),
        (0.0, 4),
        (-0.01, 5),
        (23.999, 4),
        (24.0, 3),
        (60.0, 3),
        (60.01, 1),
    ],
)
def test_flash_bin_boundaries(flash, basic):
    out = safety.score_chem21_she("bin", inputs=_inputs(flash_point_c=flash))
    assert out["chem21_safety_score"] == basic


def test_no_flash_in_range_returns_none_for_a_bin():
    for step in range(-1000, 1001, 7):
        out = safety.score_chem21_she("bin", inputs=_inputs(flash_point_c=float(step)))
        assert out["chem21_safety_score"] in {1, 3, 4, 5, 7}
        assert out["chem21_unavailable_reason"] not in {
            "flash_point_missing", "safety_score_missing",
        }
    missing = safety.score_chem21_she("bin", inputs=_inputs(flash_point_c=None))
    assert missing["chem21_safety_score"] is None
    assert missing["chem21_unavailable_reason"] == "flash_point_missing"


def _chem21_sort_ids(routes, direction: str) -> list[str]:
    def sort_key(route):
        value = tea._planner_route_metric(route, "max_stage_chem21_safety")
        missing = value is None
        original = int(route.get("rank") or 0)
        if direction == "max":
            return (missing, -(value or 0.0), original)
        return (missing, value if value is not None else math.inf, original)

    return [route["id"] for route in sorted(routes, key=sort_key)]


def test_planner_chem21_direction_must_fire():
    routes = [
        {
            "id": "A", "rank": 1,
            "steps": [
                {"chem21_safety_score": 2},
                {"chem21_safety_score": 3},
            ],
        },
        {
            "id": "B", "rank": 2,
            "steps": [
                {"chem21_safety_score": 7},
                {"chem21_safety_score": 8},
            ],
        },
    ]
    assert tea._PLANNER_SORT_OBJECTIVES["max_stage_chem21_safety"] == "min"
    assert tea._PLANNER_SORT_OBJECTIVES["max_stage_chem21_worst"] == "min"
    assert "min_stage_chem21_safety" not in tea._PLANNER_SORT_OBJECTIVES
    registered = tea._PLANNER_SORT_OBJECTIVES["max_stage_chem21_safety"]
    assert _chem21_sort_ids(routes, registered) == ["A", "B"]
    inverted = _chem21_sort_ids(routes, "max")
    assert inverted == ["B", "A"]
    assert inverted != _chem21_sort_ids(routes, registered)


def test_green_screen_g_score_default_and_explicit_are_ident():
    omitted = parse_tool_result(green_screens.screen_green_solvent_candidates(
        **_GREEN_IDENT_QUERY,
    ))
    explicit = parse_tool_result(green_screens.screen_green_solvent_candidates(
        **_GREEN_IDENT_QUERY, metric="g_score",
    ))
    omitted_blob = json.dumps(omitted, sort_keys=True, default=str).encode()
    explicit_blob = json.dumps(explicit, sort_keys=True, default=str).encode()
    assert hashlib.sha256(omitted_blob).hexdigest() == _GREEN_IDENT_SHA256
    assert hashlib.sha256(explicit_blob).hexdigest() == _GREEN_IDENT_SHA256
    assert "metric" not in omitted["data"]
    assert "chem21_safety_score" not in json.dumps(omitted["data"])


def test_green_screen_chem21_metric_stamps_eligible_set():
    payload = parse_tool_result(green_screens.screen_green_solvent_candidates(
        feed_polymers=["LDPE", "PP"], target_polymer="LDPE", limit=3,
        metric="chem21_safety",
    ))["data"]
    assert payload["success"] is True
    assert payload["metric"] == "chem21_safety"
    assert "eligible_candidate_count" in payload
    assert payload["eligible_candidate_count"] >= 1
    assert "maximum_chem21_score" in payload
    ranked = payload["ranked_candidates"]
    scores = [row["chem21_safety_score"] for row in ranked]
    assert scores == sorted(scores)
    assert all(row.get("g_score") is None or row["g_score"] != row["chem21_safety_score"]
               for row in ranked)


def test_schema_count_stays_29():
    assert len(tool_schemas()) == 30  # find_plastchem_contaminants 2026-10-05, optimize_waste_pathway 2026-10-03, tea_tornado 2026-10-07
    names = {item["name"] for item in tool_schemas()}
    assert "score_chem21_she" not in names
    assert "estimate_thermal_properties" not in names


_SUBSTITUTION_IDENT_QUERY = dict(
    feed_polymers=["LDPE", "PP"],
    route_steps=[{"dissolved_polymer": "LDPE", "solvent": "Toluene", "temperature_c": 80}],
)


# Re-pinned 2026-09-25 for the v3 safety snapshot (the payload carries the corrected safety fields), and 2026-09-26
# for the rebuilt snapshot and the new excluded_for_missing_retained_value count; the default and the explicit
# g_score payloads are still identical, which is what this pins. Re-pinned 2026-10-24 for the retained-polymer limit
# (max_retained_pct, default 3 wt%): this query's candidates and recommendation are unchanged; the payload gains the
# limit and its words in selection_basis, and with max_retained_pct=None it hashes to the previous pin.
# Re-pinned 2026-10-15 (explore branch) for pressure_basis, as above.
# 27 conditions without a stored PP value are counted as excluded_for_missing_retained_value.
_SUBSTITUTION_IDENT_SHA256 = (
    "829d86c17bc4ed9efbfc03319f7ca391717e0c990a96847b05b2526b64e092c2"
)


def test_packed_table6_114_vs_144_must_fire():
    recommended = {
        "chem21_safety_score": 1,
        "chem21_health_score": 1,
        "chem21_environment_score": 4,
    }
    problematic = {
        "chem21_safety_score": 1,
        "chem21_health_score": 4,
        "chem21_environment_score": 4,
    }
    assert chem21._chem21_ranking(1, 1, 4)[0] == "recommended"
    assert chem21._chem21_ranking(1, 4, 4)[0] == "problematic"
    assert chem21._chem21_ranking(7, 1, 1)[0] == "problematic"
    assert chem21._chem21_ranking(6, 6, 1)[0] == "problematic"
    assert chem21._chem21_worst(recommended) == 4
    assert chem21._chem21_worst(problematic) == 14


def _chem21_worst_sort_ids(routes):
    def sort_key(route):
        value = tea._planner_route_metric(route, "max_stage_chem21_worst")
        missing = value is None
        original = int(route.get("rank") or 0)
        return (missing, value if value is not None else math.inf, original)
    return [route["id"] for route in sorted(routes, key=sort_key)]


def test_packed_swapped_original_rank_must_fire():
    def make(rank_a: int, rank_b: int):
        return [
            {
                "id": "A", "rank": rank_a,
                "steps": [{
                    "chem21_safety_score": 1,
                    "chem21_health_score": 1,
                    "chem21_environment_score": 4,
                }],
            },
            {
                "id": "B", "rank": rank_b,
                "steps": [{
                    "chem21_safety_score": 1,
                    "chem21_health_score": 4,
                    "chem21_environment_score": 4,
                }],
            },
        ]
    assert _chem21_worst_sort_ids(make(1, 2)) == ["A", "B"]
    assert _chem21_worst_sort_ids(make(2, 1)) == ["A", "B"]


def test_table6_disagrees_with_max_on_127_of_1000():
    n = 0
    for s in range(1, 11):
        for h in range(1, 11):
            for e in range(1, 11):
                word, _ = chem21._chem21_ranking(s, h, e)
                by_max, _ = chem21._chem21_ranking(max(s, h, e), 1, 1)
                if word != by_max:
                    n += 1
    assert n == 127


def test_substitution_default_and_g_score_are_ident():
    omitted = parse_tool_result(green_screens.screen_route_solvent_substitutions(
        **_SUBSTITUTION_IDENT_QUERY,
    ))
    explicit = parse_tool_result(green_screens.screen_route_solvent_substitutions(
        **_SUBSTITUTION_IDENT_QUERY, metric="g_score",
    ))
    omitted_blob = json.dumps(omitted, sort_keys=True, default=str).encode()
    explicit_blob = json.dumps(explicit, sort_keys=True, default=str).encode()
    assert hashlib.sha256(omitted_blob).hexdigest() == _SUBSTITUTION_IDENT_SHA256
    assert hashlib.sha256(explicit_blob).hexdigest() == _SUBSTITUTION_IDENT_SHA256
    assert "metric" not in omitted["data"]


def test_planner_route_point_stamps_table6_rule():
    route = {
        "sequence": ["PS"],
        "solvent_mapping": {},
        "complete": True,
        "bottleneck_selectivity_pct": 1.0,
        "peak_temperature_c": 80.0,
        "steps": [{
            "chem21_safety_score": 1,
            "chem21_health_score": 1,
            "chem21_environment_score": 4,
        }],
    }
    point = tea._planner_route_point(
        route, handle="h", original_rank=1, new_rank=1,
        objective="max_stage_chem21_worst", x_metric=None, y_metric=None,
    )
    assert point["chem21_ranking_rule"] == "table6_band_then_max"
    assert point["max_stage_chem21_worst"] == 4


def test_planner_route_point_reports_the_least_safe_band_and_score_not_the_sort_key():
    """A route ranking showed the sort key 17.0 as a CHEM21 score; it is 10 × band + the worst score."""
    route = {
        "sequence": ["PP", "PS"], "solvent_mapping": {}, "complete": True, "bottleneck_selectivity_pct": 1.0,
        "peak_temperature_c": 160.0,
        "steps": [
            {"chem21_safety_score": 1, "chem21_health_score": 2, "chem21_environment_score": 7, "g_score": 5.4},
            {"chem21_safety_score": 3, "chem21_health_score": 2, "chem21_environment_score": 3, "g_score": 6.1},
        ],
    }
    point = tea._planner_route_point(
        route, handle="h", original_rank=1, new_rank=1,
        objective="max_stage_chem21_worst", x_metric=None, y_metric=None,
    )
    assert point["max_stage_chem21_worst"] == 17
    assert (point["chem21_least_safe_band"], point["chem21_least_safe_worst_score"]) == ("problematic", 7)
    assert point["min_stage_g_score"] == 5.4


def test_a_route_with_an_unscored_stage_has_no_route_value():
    """A minimum or maximum over the scored stages alone flattered a route with an unscored solvent."""
    steps = [{"chem21_safety_score": 1, "chem21_health_score": 2, "chem21_environment_score": 7, "g_score": 8.0},
             {"g_score": None}]
    route = {"sequence": ["PP", "PS"], "solvent_mapping": {}, "complete": True, "steps": steps}
    assert tea._planner_route_metric(route, "min_stage_g_score") is None
    assert tea._planner_route_metric(route, "max_stage_chem21_worst") is None
    point = tea._planner_route_point(
        route, handle="h", original_rank=1, new_rank=1,
        objective="max_stage_chem21_worst", x_metric=None, y_metric=None,
    )
    assert point["chem21_least_safe_band"] is None
    assert separation._min_stage_g_score(steps) is None
    assert separation._min_stage_g_score([{"g_score": 8.0}, {"g_score": 6.0}]) == 6.0


def test_a_chem21_ranking_reads_the_snapshot_without_include_pubchem():
    """Without include_pubchem every solvent used to rank as missing its CHEM21 score (review finding A01-R1)."""
    out = parse_tool_result(safety.compare_solvent_safety_at_conditions(
        candidates=[{"solvent_name": "toluene"}, {"solvent_name": "ethanol"}, {"solvent_name": "THF"}],
        include_pubchem=False, rank_by="chem21",
    ))
    ranking = out["data"]["ranking"]
    assert [entry["missing"] for entry in ranking] == [None, None, None]
    assert [entry["solvent"] for entry in ranking][:2] == ["Ethanol", "Toluene"]


def test_a_solvent_without_a_flash_point_says_whether_it_burns():
    """Dichloromethane read as 'flash point not available', though CHEM21 scores it non-flammable. Only the sources'
    own 'does not burn' removes the gap: without a flammability statement a liquid can still flash above 60 °C."""
    dcm = safety.build_safety_profile("dichloromethane", include_pubchem=True)
    chloroform = safety.build_safety_profile("chloroform", include_pubchem=True)
    assert dcm["physical_properties"]["flash_point_c"] is None
    assert dcm["physical_properties"]["flash_point_note"] == (
        "not in the sources; not classified as flammable (no flammability hazard statement)")
    assert "flash_point_c" in dcm["data_gaps"]
    assert chloroform["physical_properties"]["flash_point_note"] == "none: its sources say it does not burn"
    assert "flash_point_c" not in chloroform["data_gaps"]
    card = parse_tool_result(safety.get_solvent_safety_card("dichloromethane", include_pubchem=True))
    assert "not classified as flammable" in card["display"]
    assert card["data"]["comparison_rows"][0]["flash_point_note"].startswith("not in the sources")
    assert "flash_point_note" not in safety.build_safety_profile("toluene", include_pubchem=True)["physical_properties"]


_SEVEN = [
    "H301: synthetic statement one",   "H302: synthetic statement two",
    "H311: synthetic statement three", "H312: synthetic statement four",
    "H315: synthetic statement five",  "H319: synthetic statement six",
    "H331: synthetic statement seven",
]


def test_v2_schema_statements_never_truncated():
    from dissolve import thermodynamics as thermo
    for key in thermo._solvent_admission_rows():
        out = safety.score_chem21_she(key)
        assert out["chem21_inputs"]["statements_truncated"] is False


def test_truncation_schema_must_fire_two_sided():
    v1_shaped = safety.score_chem21_she(
        "schema-probe",
        inputs=_inputs(flash_point_c=20.0, statements=_SEVEN),
    )
    assert v1_shaped["chem21_inputs"]["statements_truncated"] is True
    v2_shaped = safety.score_chem21_she(
        "schema-probe",
        inputs=_inputs(
            flash_point_c=20.0, statements=_SEVEN, ghs_basis="clp_echa",
        ),
    )
    assert v2_shaped["chem21_inputs"]["statements_truncated"] is False


def test_ghs_basis_distribution_production():
    from collections import Counter

    from dissolve import thermodynamics as thermo
    counts = Counter()
    for key in thermo._solvent_admission_rows():
        out = safety.score_chem21_she(key)
        counts[out["chem21_inputs"].get("ghs_basis")] += 1
    # v3 serves each solvent's own EU classification (eu_classification.v2.json); no national list is a basis.
    assert counts["EU classification"] == 702          # 701 before every lead-registrant record was read
    assert counts["not classified in the EU"] == 44
    assert counts["no EU classification found"] == 36
    assert counts["no EU data"] == 4
    assert sum(counts.values()) == 786


def test_nonbasis_severe_count_production():
    from dissolve import thermodynamics as thermo
    n = 0
    for key in thermo._solvent_admission_rows():
        out = safety.score_chem21_she(key)
        if out["chem21_inputs"].get("nonbasis_severe"):
            n += 1
    assert n == 427  # v3: severe codes PubChem lists that the solvent's own EU classification does not


def test_ethanol_nonbasis_disclosure():
    out = safety.score_chem21_she("ethanol")
    rows = out["chem21_inputs"]["nonbasis_severe"]
    codes = [item["code"] if isinstance(item, dict) else item for item in rows]
    assert codes == ["H340", "H350", "H360", "H372"]
    for item in rows:
        sources = item["sources"] if isinstance(item, dict) else []
        assert sources == ["NITE-CMC"]


# --- worst-of-three is the DEFAULT CHEM21 metric (owner 2026-08-30) ---

def _sha(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def test_chem21_alias_is_worst_of_three_on_both_screens():
    q = dict(feed_polymers=["LDPE", "PP"], target_polymer="LDPE", limit=3)
    alias = parse_tool_result(green_screens.screen_green_solvent_candidates(**q, metric="chem21"))["data"]
    worst = parse_tool_result(green_screens.screen_green_solvent_candidates(**q, metric="chem21_worst"))["data"]
    assert alias["success"] is True and alias["metric"] == "chem21_worst"
    assert _sha(alias) == _sha(worst)
    saf = parse_tool_result(green_screens.screen_green_solvent_candidates(**q, metric="chem21_safety"))["data"]
    assert _sha(alias) != _sha(saf)          # counter-case: the alias is NOT the Safety sub-score


def test_chem21_alias_does_not_touch_the_g_score_default():
    omitted = parse_tool_result(green_screens.screen_green_solvent_candidates(**_GREEN_IDENT_QUERY))
    blob = json.dumps(omitted, sort_keys=True, default=str).encode()
    assert hashlib.sha256(blob).hexdigest() == _GREEN_IDENT_SHA256


def test_planner_chem21_alias_resolves_to_worst_not_a_third_objective():
    assert "max_stage_chem21" not in tea._PLANNER_SORT_OBJECTIVES
    assert tea._PLANNER_OBJECTIVE_ALIASES["max_stage_chem21"] == "max_stage_chem21_worst"
    routes = [
        {"id": "A", "rank": 1, "steps": [{"chem21_safety_score": 1, "chem21_health_score": 1, "chem21_environment_score": 4}]},
        {"id": "B", "rank": 2, "steps": [{"chem21_safety_score": 1, "chem21_health_score": 4, "chem21_environment_score": 4}]},
    ]
    a = tea._planner_route_metric(routes[0], "max_stage_chem21_worst")
    b = tea._planner_route_metric(routes[1], "max_stage_chem21_worst")
    assert (a, b) == (4.0, 14.0)


def test_agent_surface_names_worst_of_three_as_the_default_chem21_metric():
    from dissolve.agent import tool_schemas
    schemas = {t["name"]: t for t in tool_schemas()}
    assert len(schemas) == 30  # find_plastchem_contaminants 2026-10-05, optimize_waste_pathway 2026-10-03, tea_tornado 2026-10-07
    for name in ("screen_green_solvent_candidates", "screen_route_solvent_substitutions"):
        enum = [x for x in schemas[name]["parameters"]["properties"]["metric"].get("enum") or [] if x is not None]
        assert enum == ["g_score", "chem21", "chem21_safety", "chem21_worst"], (name, enum)
        assert "worst of Safety/Health/Environment" in schemas[name]["description"]
    assert "max_stage_chem21 = CHEM21 worst" in schemas["rank_landscape"]["description"]


def test_unknown_metric_still_refuses():
    out = parse_tool_result(green_screens.screen_green_solvent_candidates(
        feed_polymers=["LDPE", "PP"], target_polymer="LDPE", limit=3, metric="chem21_mean"))["data"]
    assert out["success"] is False and out["error_code"] == "invalid_metric"


# --- from test_pubchem_snapshot.py: PubChem snapshot cache and explicit CID fetch. Not a test_safety*.py inventory.
_SNAPSHOT = safety._SNAPSHOT_DEFAULT


# v3, rebuilt 2026-09-25 from the same pull with the corrected readers (safety_snapshot.py).
_SNAPSHOT_SHA256 = (
    "320a77f59c33ea5cc2b50be2d9308382bab404c40c9eae981a1ef438207a930f"
)


_LIVE_HEADINGS = (
    "Flash Point", "Autoignition Temperature", "Vapor Pressure",
    "GHS Classification", "Non-Human Toxicity Values",
    "Environmental Biodegradation",
    "NIOSH Recommendations", "OSHA Standards",
)


_FETCHED_AT = "2026-08-28T21:29:23.217777+00:00"


_TOLUENE = "Toluene"


_TOLUENE_CID = 1140


_MISS_CID = 1


def _data(raw: str) -> dict:
    return parse_tool_result(raw)["data"]


def _forget_fetched_headings():
    """So that a heading fetched by an earlier test cannot stand in for a fetch that _nothing_live would catch."""
    pubchem_readers._heading.cache_clear()
    pubchem_readers._pubchem.cache_clear()


def _empty_payload(_url: str) -> dict:
    parsed = urllib.parse.urlparse(_url)
    heading = urllib.parse.parse_qs(parsed.query).get("heading", [None])[0]
    if heading == "Biodegradation":
        raise AssertionError("CID path must not fetch heading Biodegradation")
    return {}


def test_registry_keeps_cid_tool_after_thermal_estimator_retirement():
    names = {tool.name for tool in agent.REGISTRY}
    assert len(agent.REGISTRY) == 34  # find_plastchem_contaminants 2026-10-05, optimize_waste_pathway 2026-10-03, tea_tornado 2026-10-07
    assert len(EXPECTED_REGISTRY_NAMES) == 34
    assert names == EXPECTED_REGISTRY_NAMES
    assert "fetch_solvent_safety_by_cid" in names
    assert "estimate_thermal_properties" not in names
    assert "fetch_solvent_safety_by_cid" not in PUBCHEM
    assert pubchem_readers._HEADINGS == _LIVE_HEADINGS
    assert "Biodegradation" not in pubchem_readers._HEADINGS


def test_cached_card_via_registry_is_snapshot_with_network_forbidden():
    _forget_fetched_headings()
    raw = agent.call(
        "get_solvent_safety_card",
        solvent_name=_TOLUENE,
        include_pubchem=True,
    )
    payload = _data(raw)
    assert payload["success"] is True
    profile = payload["safety_profile"]
    physical = profile["physical_properties"]
    assert physical["flash_point_c"] is not None
    assert profile["ghs"].get("signal_word")
    assert profile["occupational_exposure_limits"]
    assert profile["toxicity"]["biodegradation"]
    origin = payload["field_origin"]
    for key in (
        "flash_point_c", "ghs", "occupational_exposure_limits", "biodegradation",
    ):
        assert origin[key]["source"] == "snapshot"
        assert origin[key]["fetched_at"] == _FETCHED_AT
    assert profile["provenance"]["pubchem_source"] == "snapshot"
    assert "source: live" not in json.dumps(payload)
    assert source_basis_for(
        "get_solvent_safety_card", payload, {"include_pubchem": True},
    ) == "safety_local"


def test_screens_and_compare_complete_offline():
    _forget_fetched_headings()
    green = _data(agent.call(
        "screen_green_solvent_candidates",
        feed_polymers=["LDPE", "PP"],
        target_polymer="LDPE",
        limit=3,
    ))
    assert green["success"] is True
    compare = _data(agent.call(
        "compare_solvent_safety_at_conditions",
        candidates=[{"solvent_name": _TOLUENE, "operating_temp_c": 80}],
        include_pubchem=True,
    ))
    assert compare["success"] is True
    assert "source: live" not in json.dumps(compare)
    route = _data(agent.call(
        "screen_route_solvent_substitutions",
        feed_polymers=["LDPE", "PP"],
        route_steps=[{
            "dissolved_polymer": "LDPE",
            "solvent": _TOLUENE,
            "temperature_c": 80,
        }],
        include_pubchem=True,
    ))
    assert route["success"] is True
    assert "source: live" not in json.dumps(route)


def test_cid_outside_snapshot_is_named_miss(monkeypatch):
    _forget_fetched_headings()
    monkeypatch.setattr(
        safety, "_local_properties",
        lambda query: {"name": query, "cid": _MISS_CID},
    )
    payload = _data(agent.call(
        "get_solvent_safety_card",
        solvent_name="not-in-snapshot",
        include_pubchem=True,
    ))
    assert payload["success"] is False
    assert payload["error_code"] == "safety_snapshot_miss"
    assert payload["cid"] == _MISS_CID
    assert str(_MISS_CID) in payload.get("error", "")
    assert "safety_profile" not in payload


def test_decoy_same_size_file_is_digest_mismatch(tmp_path, monkeypatch):
    decoy = tmp_path / "decoy.duckdb"
    decoy.write_bytes(b"\x00" * _SNAPSHOT.stat().st_size)
    assert decoy.stat().st_size == _SNAPSHOT.stat().st_size
    assert hashlib.sha256(decoy.read_bytes()).hexdigest() != _SNAPSHOT_SHA256
    monkeypatch.setenv("DISSOLVE_SAFETY_SNAPSHOT", str(decoy))
    payload = _data(agent.call(
        "get_solvent_safety_card",
        solvent_name=_TOLUENE,
        include_pubchem=True,
    ))
    assert payload["success"] is False
    assert payload["error_code"] == "snapshot_digest_mismatch"
    assert payload.get("digest") != _SNAPSHOT_SHA256


def test_snapshot_internal_mismatch_count_for_all_987():
    loaded = safety._load_snapshot()
    connection = loaded["connection"]
    typed_rows = connection.execute("SELECT * FROM pubchem_safety").fetchall()
    columns = loaded["columns"]
    mismatches = 0
    for values in typed_rows:
        record = dict(zip(columns, values))
        cid = int(record["cid"])
        served = safety._snapshot_pubchem(cid)
        typed_map = {
            "flash_point_c": record.get("flash_point_c"),
            "autoignition_c": record.get("autoignition_c"),
            "vapor_pressure_kpa": record.get("vapor_pressure_kpa"),
            "ghs_signal_word": record.get("ghs_signal_word"),
            "ghs_pictograms": safety._json_field(record.get("ghs_pictograms")) or [],
            "ghs_hazard_statements": safety._json_field(
                record.get("ghs_hazard_statements")
            ) or [],
            "occupational_exposure_limits": safety._json_field(
                record.get("occupational_exposure_limits")
            ) or [],
            "ld50_values": safety._json_field(record.get("ld50_values")) or [],
            "lc50_values": safety._json_field(record.get("lc50_values")) or [],
            "biodegradation": safety._json_field(record.get("biodegradation")) or [],
        }
        if isinstance(typed_map["biodegradation"], str):
            typed_map["biodegradation"] = [typed_map["biodegradation"]]
        pairs = (
            ("flash_point_c", served.get("flash_point_c"), typed_map["flash_point_c"]),
            ("autoignition_c", served.get("autoignition_c"), typed_map["autoignition_c"]),
            (
                "vapor_pressure_kpa",
                served.get("vapor_pressure_kpa"),
                typed_map["vapor_pressure_kpa"],
            ),
            (
                "ghs_signal_word",
                (served.get("ghs") or {}).get("signal_word"),
                typed_map["ghs_signal_word"],
            ),
            (
                "ghs_pictograms",
                (served.get("ghs") or {}).get("pictograms") or [],
                typed_map["ghs_pictograms"] if isinstance(typed_map["ghs_pictograms"], list) else [],
            ),
            (
                "ghs_hazard_statements",
                (served.get("ghs") or {}).get("hazard_statements") or [],
                typed_map["ghs_hazard_statements"] if isinstance(typed_map["ghs_hazard_statements"], list) else [],
            ),
            (
                "occupational_exposure_limits",
                served.get("occupational_exposure_limits") or [],
                typed_map["occupational_exposure_limits"] if isinstance(typed_map["occupational_exposure_limits"], list) else [],
            ),
            (
                "ld50_values",
                served.get("ld50_values") or [],
                typed_map["ld50_values"] if isinstance(typed_map["ld50_values"], list) else [],
            ),
            (
                "lc50_values",
                served.get("lc50_values") or [],
                typed_map["lc50_values"] if isinstance(typed_map["lc50_values"], list) else [],
            ),
            (
                "biodegradation",
                served.get("biodegradation") or [],
                typed_map["biodegradation"] if isinstance(typed_map["biodegradation"], list) else [],
            ),
        )
        for _name, got, want in pairs:
            if _empty(got) and _empty(want):
                continue
            if _empty(want) and not _empty(got):
                mismatches += 1
                continue
            if not _same(got, want):
                mismatches += 1
    assert mismatches == 0


def _empty(value) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _same(got, want) -> bool:
    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
        return math.isclose(float(got), float(want), rel_tol=1e-9, abs_tol=1e-9)
    return got == want


def test_biodegradation_after_rename_vs_broken_heading():
    _forget_fetched_headings()
    payload = _data(agent.call(
        "get_solvent_safety_card",
        solvent_name=_TOLUENE,
        include_pubchem=True,
    ))
    served = payload["safety_profile"]["toxicity"]["biodegradation"]
    assert served
    # v3 dropped the always-empty column that recorded v1's broken "Biodegradation" heading.
    columns = {row[0] for row in safety._load_snapshot()["connection"].execute("DESCRIBE pubchem_safety").fetchall()}
    assert "biodegradation_broken_heading" not in columns


_FETCHED_CARD_SHA256 = (
    "9f1e1987e88d29a1ced01318cf0a1f9d23aa1069e5818a809d0cf7ef328d4af3"
)


def test_cid_path_cassette_fetches_eight_names_never_biodegradation(monkeypatch):
    seen: list[str] = []

    def fake_request(url: str) -> dict:
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        heading = qs.get("heading", [None])[0]
        seen.append(heading)
        assert heading != "Biodegradation"
        return _empty_payload(url)

    monkeypatch.setattr(pubchem_readers, "_request_json", fake_request)
    _forget_fetched_headings()
    before = hashlib.sha256(_SNAPSHOT.read_bytes()).hexdigest()
    payload = _data(agent.call("fetch_solvent_safety_by_cid", cid=_TOLUENE_CID))
    after = hashlib.sha256(_SNAPSHOT.read_bytes()).hexdigest()
    assert payload["success"] is True
    assert payload["persisted"] is False
    assert after == before == _SNAPSHOT_SHA256
    assert len(seen) == 8
    assert set(seen) == set(_LIVE_HEADINGS)
    assert "Biodegradation" not in seen
    assert payload["safety_profile"]["provenance"]["pubchem_source"] == "live"
    assert payload["safety_profile"]["provenance"]["pubchem_fetched_at"]
    assert payload["field_origin"] or payload["safety_profile"]["provenance"]["pubchem_source"] == "live"
    signature = inspect.signature(safety.fetch_solvent_safety_by_cid)
    assert list(signature.parameters) == ["cid"]
    missing = _data(agent.call("fetch_solvent_safety_by_cid"))
    assert missing["success"] is False
    assert missing["error_code"] == "missing_cid"
    invalid = _data(agent.call("fetch_solvent_safety_by_cid", cid="toluene"))
    assert invalid["success"] is False
    assert invalid["error_code"] == "invalid_cid"


_ECHA = "European Chemicals Agency (ECHA)"


def _pubchem_page(url: str) -> dict:
    """A made-up page of one heading, laid out as PubChem lays it out."""
    lines = {
        "Flash Point": [("CAMEO", "40 °F (NTP, 1992)"), ("HSDB", "4 °C (39 °F) (Closed Cup)")],
        "Autoignition Temperature": [("CAMEO", "896 °F (USCG, 1999)"), ("ICSC", "480 °C")],
        "Vapor Pressure": [("HSDB", "28.4 mm Hg at 25 °C"), ("ICSC", "Vapor pressure, kPa at 25 °C: 3.8")],
        "GHS Classification": [
            (_EU, "H225: Highly flammable liquid and vapour [Danger]"), (_ECHA, "H225 (97%): Flammable"),
            (_ECHA, "H315 (26%): Causes irritation [Warning]"), (_ECHA, "H315: Causes skin irritation"),
            (_ECHA, "H304 (8%): May be fatal if swallowed [Danger]")],
        "Non-Human Toxicity Values": [("HSDB", f"LD50 {route} mg/kg") for route in (
            "Rabbit skin 12124", "Mouse intravenous 90", "Rat dermal 9000", "Mouse oral 7000", "Rat oral 5000",
            "Rat inhalation 8000")] + [("HSDB", "LC50 Mouse 400 ppm/24 hr")],
        "NIOSH Recommendations": [("NIOSH", "Recommended Exposure Limit: 10 Hour Time-Weighted Average: 100 ppm")],
    }
    heading = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["heading"][0]
    if heading not in lines:
        raise urllib.error.HTTPError(url, 404, "PUGVIEW.NotFound", None, None)
    page = _heading_payload(*lines[heading])
    section = page["Record"]["Section"][0]
    section["TOCHeading"] = heading
    if heading == "GHS Classification":
        for info in section["Information"]:
            info["Name"] = "GHS Hazard Statements"
    return page


def test_the_whole_fetched_card_is_pinned(monkeypatch):
    """Every field of one card built from PubChem pages, two of eight missing; only the clock time is left out."""
    urls = []

    def urlopen(request, timeout):
        urls.append(request.full_url)
        return io.BytesIO(json.dumps(_pubchem_page(request.full_url)).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(pubchem_readers.time, "sleep", lambda _seconds: None)  # between the tries of a missing page
    _forget_fetched_headings()
    raw = agent.BY_NAME["fetch_solvent_safety_by_cid"].fn(cid=_TOLUENE_CID)
    _forget_fetched_headings()
    fetched_at = json.loads(raw)["data"]["safety_profile"]["provenance"]["pubchem_fetched_at"]
    raw = raw.replace(fetched_at, "<fetched at>")
    data = json.loads(raw)["data"]
    assert data["safety_profile"]["provenance"]["pubchem_failed_headings"] == [
        "Environmental Biodegradation", "OSHA Standards"]
    assert len(set(urls)) == 8
    assert hashlib.sha256(raw.encode("utf-8")).hexdigest() == _FETCHED_CARD_SHA256


def test_doctor_adds_snapshot_pin_after_registry_only(tmp_path, monkeypatch):
    monkeypatch.delenv("META_MUSE_API_KEY", raising=False)
    monkeypatch.delenv("DISSOLVE_SAFETY_SNAPSHOT", raising=False)
    report = doctor_report(tmp_path, model_alias="muse-spark")
    names = [c["name"] for c in report["checks"]]
    assets_at = names.index("Scientific assets")
    assert names[assets_at] == "Scientific assets"
    assert names[assets_at + 1] == "Published hazard Methods"
    assert names[assets_at + 2] == "Tool registry"
    assert names[assets_at + 3] == "PubChem safety snapshot"
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["Scientific assets"]["checked"] == 5
    assert by_name["Scientific assets"]["detail"] == "5 checksums verified"
    assert by_name["Tool registry"]["detail"] == "34 registered names"
    snap = by_name["PubChem safety snapshot"]
    assert snap["status"] == "pass"
    assert snap["digest"] == _SNAPSHOT_SHA256
    assert snap["expected"] == _SNAPSHOT_SHA256
    assert os.path.expanduser(snap["path"]) == str(_SNAPSHOT)
    methods = by_name["Published hazard Methods"]
    assert methods["detail"] == (
        "n=990 GSK=130 GreenSolventDB=846 neither=14 (published 130/840/20) both=128 "
        "MAE=0.30 signed=+0.01 floor=6.0 unsourced"
    )
    assert methods["n"] == 990
    assert methods["served_gsk"] == 130
    assert methods["served_green"] == 846
    assert methods["served_neither"] == 14
    assert methods["both_table_hits"] == 128
    assert methods["mae_2dp"] == 0.3
    assert methods["default_minimum_g_score"] == 6.0


# --- from test_evaluate_safety_standing.py: evaluate / lookup comparison rows stamp safety_standing.
def _data_evaluate_safety_standing(raw: str) -> dict:
    envelope = json.loads(raw)
    assert set(envelope) == {"display", "data"}
    return envelope["data"]


def _record_by_label(label: str) -> dict:
    return next(
        record for record in tea._records()
        if str(record.get("label") or "").casefold() == label
    )


def _public_from_record(record: dict, **overrides) -> dict:
    cfg = record["config"]
    scenario = {
        "target_polymer": cfg["target_plastic"],
        "solvent": cfg["solvent"],
        "target_mass_percent": cfg["target_plastic_percent"],
        "processing_capacity_mt_per_yr": cfg["processing_capacity"],
        "energy_case": cfg["energy_case"],
        "dissolution_temperature_c": cfg["dissolution_temperature_c"],
        "precipitation_temperature_c": cfg["precipitation_temperature_c"],
        "solvent_price_usd_per_kg": cfg["solvent_price"],
        "solvent_loss_pct": cfg["solvent_loss_pct"],
        "feedstock_distance_km": cfg["feedstock_distance_km"],
        "dissolution_capacity": cfg["dissolution_capacity"],
        "labor_cost_usd_per_employee_yr": cfg["labor_cost"],
    }
    scenario.update(overrides)
    return scenario


def test_evaluate_comparison_rows_stamp_not_requested(monkeypatch):
    _forbid_live(monkeypatch)
    c1 = _record_by_label("ldpe-route-c1")
    payload = _data_evaluate_safety_standing(tea.evaluate_tea_lca_scenarios(
        [_public_from_record(c1)], engine_mode="auto",
    ))
    assert payload.get("success") is True
    rows = payload["comparison_rows"]
    assert len(rows) == 1
    assert rows[0]["safety_standing"] == {"status": "not_requested"}
    assert rows[0]["safety_standing"]["status"] != "evaluated"


def test_evaluate_process_evaluate_stamps_not_requested(monkeypatch):
    _forbid_live(monkeypatch)
    c1 = _record_by_label("ldpe-route-c1")
    payload = _data_evaluate_safety_standing(tea.evaluate_process(
        mode="evaluate",
        process_config=_public_from_record(c1),
        engine_mode="auto",
    ))
    assert payload.get("success") is True
    assert payload["comparison_rows"][0]["safety_standing"] == {
        "status": "not_requested",
    }


def test_two_row_evaluate_stamps_every_comparison_row(monkeypatch):
    _forbid_live(monkeypatch)
    c1 = _record_by_label("ldpe-route-c1")
    c2 = _record_by_label("ldpe-route-c2")
    payload = _data_evaluate_safety_standing(tea.evaluate_tea_lca_scenarios(
        [_public_from_record(c1), _public_from_record(c2)],
        engine_mode="auto",
    ))
    assert payload.get("success") is True
    rows = payload["comparison_rows"]
    assert len(rows) == 2
    assert {row["energy_case"] for row in rows} == {"C1", "C2"}
    for row in rows:
        assert row["safety_standing"] == {"status": "not_requested"}
    assert rows[0]["energy_case"] != rows[1]["energy_case"]


def test_lookup_comparison_rows_stamp_not_requested(monkeypatch):
    _forbid_live(monkeypatch)
    payload = _data_evaluate_safety_standing(tea.lookup_admitted_process_records(
        target_polymer="LDPE",
        solvent="Dodecane",
        energy_cases=["C1", "C2"],
    ))
    assert payload.get("success") is True
    rows = payload["comparison_rows"]
    assert len(rows) == 2
    cases = {row["energy_case"] for row in rows}
    assert cases == {"C1", "C2"}
    for row in rows:
        assert row["safety_standing"] == {"status": "not_requested"}


def test_evaluate_process_lookup_stamps_not_requested(monkeypatch):
    _forbid_live(monkeypatch)
    payload = _data_evaluate_safety_standing(tea.evaluate_process(
        mode="lookup",
        lookup_filter={
            "target_polymer": "LDPE",
            "solvent": "Dodecane",
            "energy_cases": ["C1"],
        },
    ))
    assert payload.get("success") is True
    assert payload["comparison_rows"][0]["safety_standing"] == {
        "status": "not_requested",
    }


def test_rank_copies_producer_not_requested(monkeypatch):
    c1 = _record_by_label("ldpe-route-c1")
    c2 = _record_by_label("ldpe-route-c2")
    _forbid_live(monkeypatch)
    session = new_session()
    with bind_tool_session(session):
        first = _data_evaluate_safety_standing(tea.evaluate_tea_lca_scenarios(
            [_public_from_record(c1), _public_from_record(c2)],
            engine_mode="auto",
        ))
        handle = store_handle(
            session,
            tool="evaluate_process",
            source_basis="tea_cache_exact",
            data=first,
        )
        ranked = _data_evaluate_safety_standing(tea.rank_landscape(handle=handle))
    assert first["comparison_rows"][0]["safety_standing"]["status"] == (
        "not_requested"
    )
    assert ranked.get("success") is True
    for point in ranked["landscape_points"]:
        assert point["safety_standing"] == {"status": "not_requested"}


def test_illegal_bound_standing_is_not_copied():
    assert tea._comparison_safety_standing({
        "safety_standing": {"status": "fail", "excluded": True},
    }) == {"status": "not_requested"}
    evaluated = {
        "status": "evaluated",
        "safety_profile": {"ghs_signal_word": "Danger"},
    }
    assert tea._comparison_safety_standing(
        {"safety_standing": evaluated},
    ) == evaluated
    assert tea._comparison_safety_standing(None) == {
        "status": "not_requested",
    }


def test_sensitivity_rows_stamp_not_requested(monkeypatch):
    _forbid_live(monkeypatch)
    c1 = _record_by_label("ldpe-route-c1")
    payload = _data_evaluate_safety_standing(tea.analyze_tea_sensitivity(
        _public_from_record(c1),
        parameter="solvent_price",
        engine_mode="auto",
    ))
    assert payload.get("success") is True
    rows = payload["sensitivity_rows"]
    assert len(rows) >= 2
    assert "safety_standing" not in payload
    values = {row["value"] for row in rows}
    assert len(values) >= 2
    for row in rows:
        assert row["safety_standing"] == {"status": "not_requested"}
        assert row["safety_standing"]["status"] != "evaluated"


def test_evaluate_process_sensitivity_stamps_not_requested(monkeypatch):
    _forbid_live(monkeypatch)
    c1 = _record_by_label("ldpe-route-c1")
    payload = _data_evaluate_safety_standing(tea.evaluate_process(
        mode="sensitivity",
        process_config=_public_from_record(c1),
        parameter="solvent_price",
        engine_mode="auto",
    ))
    assert payload.get("success") is True
    assert "safety_standing" not in payload
    rows = payload["sensitivity_rows"]
    assert len(rows) >= 2
    for row in rows:
        assert row["safety_standing"] == {"status": "not_requested"}
    assert rows[0]["value"] != rows[1]["value"]


def test_incomplete_sensitivity_does_not_stamp_rows(monkeypatch):
    _forbid_live(monkeypatch)
    c1 = _record_by_label("ldpe-route-c1")
    cfg = c1["config"]
    payload = _data_evaluate_safety_standing(tea.evaluate_process(
        mode="sensitivity",
        process_config={
            "target_polymer": cfg["target_plastic"],
            "solvent": cfg["solvent"],
            "dissolution_temperature_c": cfg["dissolution_temperature_c"],
        },
        parameter="solvent_price",
        engine_mode="auto",
    ))
    assert payload.get("error_code") == "incomplete_process_config"
    assert "sensitivity_rows" not in payload


def test_sensitivity_row_helper_copies_legal_standing():
    c1 = _record_by_label("ldpe-route-c1")
    fields = tea._sensitivity_row_process_fields(c1["config"])
    assert fields["safety_standing"] == {"status": "not_requested"}
    evaluated = {
        "status": "evaluated",
        "safety_profile": {"ghs_signal_word": "Danger"},
    }
    copied = tea._sensitivity_row_process_fields(
        c1["config"],
        {"safety_standing": evaluated},
    )
    assert copied["safety_standing"] == evaluated
    skipped = tea._sensitivity_row_process_fields(
        c1["config"],
        {"safety_standing": {"status": "fail", "excluded": True}},
    )
    assert skipped["safety_standing"] == {"status": "not_requested"}
    assert "excluded" not in skipped["safety_standing"]


# --- from test_finish_wash_safe.py: v3 §8 commit 2: finish() is wash-safe. Fixture plus omitted-contaminants inertness.
def _dissolution(polymer: str, solvent: str, temperature_c: float, **extra) -> dict:
    return {
        "dissolved_polymer": polymer,
        "solvent": solvent,
        "temperature_c": temperature_c,
        "selectivity_pct": extra.get("selectivity_pct", 80.0),
        "target_solubility_pct": extra.get("target_solubility_pct", 20.0),
        "off_target_solubilities_pct": extra.get(
            "off_target_solubilities_pct", {"PET": 0.5},
        ),
    }


def _wash(solvent: str, temperature_c: float) -> dict:
    return {
        "step_kind": "wash",
        "path": "leaching",
        "solvent": solvent,
        "temperature_c": temperature_c,
        "contaminants_targeted": ["di-(2-ethylhexyl) phthalate (DEHP)"],
        "passes": True,
        "feed_state_at_step": {
            "polymers": ["LDPE", "PET", "EVOH"],
            "contaminants": ["di-(2-ethylhexyl) phthalate (DEHP)"],
            "inventory_model": "none",
        },
    }


def test_wash_bearing_fixture_does_not_keyerror_or_drop():
    finished = separation.finish_route(
        {
            "complete": True,
            "final_residue": "PET",
            "unresolved_polymers": [],
            "steps": [
                _wash("toluene", 25.0),
                _dissolution("LDPE", "cyclohexanol", 135.0),
                _dissolution("EVOH", "water", 80.0, selectivity_pct=40.0),
            ],
        },
        feed_polymers=["LDPE", "PET", "EVOH"],
    )
    assert finished["sequence"] == ["wash", "LDPE", "EVOH", "PET"]
    assert "wash" not in finished["solvent_mapping"]
    assert finished["solvent_mapping"] == {
        "LDPE": "cyclohexanol",
        "EVOH": "water",
    }
    assert finished["bottleneck_selectivity_pct"] == 40.0
    assert finished["bottleneck_target_solubility_pct"] == 20.0
    assert finished["peak_temperature_c"] == 135.0
    assert finished["steps"][0]["step_kind"] == "wash"
    assert finished["steps"][1]["step_kind"] == "dissolution"
    assert finished["steps"][2]["step_kind"] == "dissolution"


def test_two_washes_are_numbered_in_step_order():
    finished = separation.finish_route(
        {
            "complete": True,
            "final_residue": "PET",
            "steps": [
                _wash("toluene", 25.0),
                _dissolution("LDPE", "cyclohexanol", 135.0),
                _wash("acetone", 30.0),
            ],
        },
        feed_polymers=["LDPE", "PET"],
    )
    assert finished["sequence"] == ["wash 1", "LDPE", "wash 2", "PET"]
    assert list(finished["solvent_mapping"]) == ["LDPE"]


def test_peak_temperature_includes_wash():
    finished = separation.finish_route(
        {
            "complete": False,
            "final_residue": None,
            "steps": [
                _wash("toluene", 160.0),
                _dissolution("LDPE", "cyclohexanol", 105.0),
            ],
        },
        feed_polymers=["LDPE", "PET"],
    )
    assert finished["peak_temperature_c"] == 160.0
    assert finished["sequence"] == ["wash", "LDPE"]


def test_dissolution_only_route_keeps_polymer_sequence():
    finished = separation.finish_route(
        {
            "complete": True,
            "final_residue": "PP",
            "steps": [
                _dissolution("LDPE", "toluene", 105.0),
            ],
        },
        feed_polymers=["LDPE", "PP"],
    )
    assert finished["sequence"] == ["LDPE", "PP"]
    assert finished["solvent_mapping"] == {"LDPE": "toluene"}
    assert finished["steps"][0]["step_kind"] == "dissolution"


def _render_tokens(tokens: list[str], *, complete: bool) -> str:
    parts: list[str] = []
    last = len(tokens) - 1
    for index, token in enumerate(tokens):
        if str(token).startswith("wash"):
            parts.append(str(token))
        elif complete and index == last:
            parts.append(f"residual {token}")
        else:
            parts.append(f"dissolve {token}")
    return " → ".join(parts)


def test_tokens_render_the_spec_sentence():
    finished = separation.finish_route(
        {
            "complete": True,
            "final_residue": "PET",
            "steps": [
                _wash("toluene", 25.0),
                _dissolution("LDPE", "cyclohexanol", 135.0),
                _dissolution("EVOH", "water", 80.0),
            ],
        },
        feed_polymers=["LDPE", "PET", "EVOH"],
    )
    assert _render_tokens(finished["sequence"], complete=True) == (
        "wash → dissolve LDPE → dissolve EVOH → residual PET"
    )


def test_wash_without_temperature_does_not_keyerror():
    finished = separation.finish_route(
        {
            "complete": False,
            "final_residue": None,
            "steps": [
                {"step_kind": "wash", "solvent": "toluene"},
                _dissolution("LDPE", "toluene", 105.0, selectivity_pct=70.0),
            ],
        },
        feed_polymers=["LDPE", "PET"],
    )
    assert finished["sequence"] == ["wash", "LDPE"]
    assert finished["peak_temperature_c"] == 105.0
    assert finished["bottleneck_selectivity_pct"] == 70.0


def test_wash_selectivity_does_not_enter_bottlenecks():
    finished = separation.finish_route(
        {
            "complete": False,
            "steps": [
                {
                    "step_kind": "wash",
                    "solvent": "toluene",
                    "temperature_c": 25.0,
                    "selectivity_pct": 1.0,
                    "target_solubility_pct": 1.0,
                    "off_target_solubilities_pct": {"PET": 99.0},
                },
                _dissolution(
                    "LDPE",
                    "toluene",
                    105.0,
                    selectivity_pct=80.0,
                    target_solubility_pct=20.0,
                    off_target_solubilities_pct={"PET": 0.5},
                ),
            ],
        },
        feed_polymers=["LDPE", "PET"],
    )
    assert finished["bottleneck_selectivity_pct"] == 80.0
    assert finished["bottleneck_target_solubility_pct"] == 20.0
    assert finished["cumulative_off_target_burden_wt_pct_sum"] == 0.5
    assert "wash" not in finished["solvent_mapping"]


def test_planner_omitted_contaminants_still_emits_no_wash():
    payload = _data(separation.plan_multistage_separation(["LDPE", "PP"]))
    assert payload["success"] is True
    assert "contaminants" in inspect.signature(
        separation.plan_multistage_separation,
    ).parameters
    sequence = payload.get("best_sequence") or payload.get("sequence")
    assert sequence
    assert all(not str(item).startswith("wash") for item in sequence)
    mapping = payload.get("solvent_mapping") or {}
    assert "wash" not in mapping
    assert "positions_considered" not in payload
    assert all(
        item.get("path") is None and item.get("feed_state_at_step") is None
        for item in (payload.get("steps") or [])
        if isinstance(item, dict)
    )


# --- from test_cli_safety.py: HAZARD_METHODS_CLI_SPEC.v1: /safety print-only copy, not a score rewrite.
_ROOT = Path(__file__).resolve().parents[1]


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


_CENSUS_JSON = _ROOT / "src" / "dissolve" / "data" / "HAZARD_METHODS.v1.json"


_CENSUS_SHA256 = "8540e6fe2f3ee780989ea15beb1b9ce0fe2aac2c81a073e271fd073997ecb150"


_KEEP_OUTS = (
    # Card builder stamped CHEM21 SH&E (v2). Methods copy / duckdb / thermo stay.
    ("src/dissolve/data/safety.duckdb", "88ce0d09ac28de17045702a8a283de6610b5fe1ab33aa5f90bf6e98edfd75a74"),
    ("src/dissolve/data/HAZARD_METHODS.published.v1.md", "a3a74ccdfc47596bc8f335097056956224407e531d9a258cad0b2656f9e9b9f9"),
    ("src/dissolve/data/HAZARD_METHODS.v1.json", _CENSUS_SHA256),
)


_FENCE = (
    "safety  published Methods 5ec2521  measured 1d97a73\n"
    "enumerating_function=get_available_solvents  scope=all  origin=built_in  n=990\n"
    "served GSK=130  GreenSolventDB=846  neither=14  (published: 130, 840, 20)\n"
    "both_table=128  leftover=1,2-dimethoxyethane (110-71-4), cis-decalin (493-01-6)\n"
    "average MAE=0.30  signed_mean=+0.01  green_lookup=own name before CAS number\n"
    "green_screen=screen_green_solvent_candidates  network=offline  floor=6.0 unsourced\n"
    "route=screen_route_solvent_substitutions  include_pubchem=False (default)\n"
    "card=get_solvent_safety_card  include_pubchem=False (default)\n"
)


def _strike_phrases() -> tuple[str, ...]:
    return (
        "562 screenable",
        "102 of the 562",
        "covers 452",
        "8 have neither",
        "100 solvents where both",
        "differ by 0.28",
    )


def _app(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, width=80, color_system=None)
    app = CliApp(
        session_id="safety-session",
        store_root=tmp_path,
        console=console,
        persist=False,
    )
    return app, buf


def _plain(buf: io.StringIO) -> str:
    return _ANSI.sub("", buf.getvalue())


def test_safety_prints_the_published_fence(tmp_path, monkeypatch):
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command("/safety") is False
    shown = _plain(buf)
    assert shown == _FENCE
    assert format_published_hazard_methods_copy() == _FENCE
    assert shown.count("\n") == 8
    assert shown.split("\n")[8] == ""


def test_safety_extra_token_is_usage(tmp_path, monkeypatch):
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command("/safety extra") is False
    shown = _plain(buf)
    assert "usage: /safety" in shown
    assert "enumerating_function=" not in shown
    assert "published Methods" not in shown


def test_safety_does_not_write_session(tmp_path, monkeypatch):
    app, _buf = _app(tmp_path, monkeypatch)
    before = copy.deepcopy(dict(app.session))
    app.handle_command("/safety")
    assert dict(app.session) == before
    assert "safety" not in app.session
    assert "g_score" not in app.session
    assert "include_pubchem" not in app.session


def test_frozen_copy_matches_census_json():
    raw = _CENSUS_JSON.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == _CENSUS_SHA256
    payload = json.loads(raw)
    census = payload["census"]
    copy_row = PUBLISHED_HAZARD_METHODS_COPY
    assert copy_row["n"] == census["n"]
    assert copy_row["served_gsk"] == census["served_gsk"]
    assert copy_row["served_green"] == census["served_green"]
    assert copy_row["served_neither"] == census["served_neither"]
    assert copy_row["both_table_hits"] == census["both_table_hits"]
    assert copy_row["mae_2dp"] == census["mae_2dp"]
    assert copy_row["signed_mean_2dp"] == census["signed_mean_2dp"]
    assert copy_row["default_minimum_g_score"] == census["default_minimum_g_score"]
    assert copy_row["measured_on_builder_sha"] == payload["measured_on_builder_sha"]
    assert [key for key, _cas in copy_row["leftover"]] == [
        row["interp_key"] for row in census["gsk_only"]
    ]
    assert [cas for _key, cas in copy_row["leftover"]] == [
        row["cas"] for row in census["gsk_only"]
    ]


def test_fence_and_package_omit_strike_phrases():
    """Counts of an older census that no text of the package may state."""
    package = "\n".join(path.read_text(encoding="utf-8") for path in Path(safety.__file__).parent.rglob("*.py"))
    assert "green_screen=screen_green_solvent_candidates" in package  # the fence is built there
    for phrase in _strike_phrases():
        assert phrase not in _FENCE
        assert phrase not in package


def test_banner_names_safety_after_solvents(tmp_path, monkeypatch):
    app, buf = _app(tmp_path, monkeypatch)
    app.banner()
    shown = _plain(buf)
    assert "/safety" in shown
    solvents_at = shown.index("/solvents")
    safety_at = shown.index("/safety")
    contaminant_at = shown.index("/contaminant")
    assert solvents_at < safety_at < contaminant_at


def _package_files_run_by(monkeypatch, call) -> set[str]:
    """The package's files whose functions ``call`` runs, with duckdb out of reach."""
    package = Path(safety.__file__).parent
    files: set[str] = set()

    def note(frame, event, _argument):
        path = Path(frame.f_code.co_filename)
        if event == "call" and package in path.parents:
            files.add(path.name)

    monkeypatch.setitem(sys.modules, "duckdb", None)
    sys.setprofile(note)
    try:
        call()
    finally:
        sys.setprofile(None)
    return files


def test_safety_and_doctor_count_the_scores_the_data_serves(tmp_path, monkeypatch):
    """Both name what a safety answer rests on. When the lookup finds one solvent less, /safety says so and doctor
    fails; when the data cannot be read, or the published file changed, doctor fails with the reason."""
    app, buf = _app(tmp_path, monkeypatch)
    lookup = safety._grid_gscore
    monkeypatch.setattr(safety, "_grid_gscore", lambda key: {} if key == "camphor" else lookup(key))
    app.handle_command("/safety")
    assert "served GSK=130  GreenSolventDB=845  neither=15  (published: 130, 840, 20)" in _plain(buf)
    check = published_hazard_methods_doctor_check(_CENSUS_JSON)
    assert (check["status"], check["served_green"], check["served_neither"]) == ("fail", 845, 15)
    assert check["detail"].startswith("census drift, expected 990/130/846/14: n=990 GSK=130 GreenSolventDB=845 neither=15")

    def unreadable(key):
        raise OSError("no such file")

    monkeypatch.setattr(safety, "_grid_gscore", unreadable)
    check = published_hazard_methods_doctor_check(_CENSUS_JSON)
    assert check["status"] == "fail" and check["detail"].endswith("could not be counted: OSError: no such file")
    monkeypatch.setattr(safety, "_grid_gscore", lookup)
    other = tmp_path / "HAZARD_METHODS.v1.json"
    other.write_text("{}")
    check = published_hazard_methods_doctor_check(other)
    assert check["status"] == "fail" and "HAZARD_METHODS.v1.json changed" in check["detail"]


def test_the_chem21_score_of_given_inputs_reads_no_data(monkeypatch):
    assert _package_files_run_by(monkeypatch, lambda: safety.score_chem21_she("water", inputs=_inputs())) == {
        "safety.py", "chem21.py", "pubchem_readers.py"}


def test_keep_outs_ident_parent_tree():
    for rel, digest in _KEEP_OUTS:
        path = _ROOT / rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


_DOCTOR_DETAIL = (
    "n=990 GSK=130 GreenSolventDB=846 neither=14 (published 130/840/20) both=128 "
    "MAE=0.30 signed=+0.01 floor=6.0 unsourced"
)


def test_doctor_published_hazard_methods_after_assets(tmp_path, monkeypatch):
    monkeypatch.delenv("META_MUSE_API_KEY", raising=False)
    report = doctor_report(tmp_path, model_alias="muse-spark")
    names = [c["name"] for c in report["checks"]]
    assets_at = names.index("Scientific assets")
    assert names[assets_at + 1] == "Published hazard Methods"
    assert names[assets_at + 2] == "Tool registry"
    assert names[:2] == ["Model provider", "Scientific assets"]


def test_doctor_published_hazard_methods_detail_and_facts(tmp_path, monkeypatch):
    monkeypatch.delenv("META_MUSE_API_KEY", raising=False)
    report = doctor_report(tmp_path, model_alias="muse-spark")
    check = next(c for c in report["checks"] if c["name"] == "Published hazard Methods")
    copy_row = PUBLISHED_HAZARD_METHODS_COPY
    assert check["status"] == "pass"
    assert check["detail"] == _DOCTOR_DETAIL
    assert check["n"] == copy_row["n"] == 990
    assert check["served_gsk"] == copy_row["served_gsk"] == 130
    assert (check["served_green"], copy_row["served_green"]) == (846, 840)
    assert (check["served_neither"], copy_row["served_neither"]) == (14, 20)
    assert check["both_table_hits"] == copy_row["both_table_hits"] == 128
    assert check["mae_2dp"] == copy_row["mae_2dp"] == 0.3
    assert check["signed_mean_2dp"] == copy_row["signed_mean_2dp"] == 0.01
    assert check["default_minimum_g_score"] == copy_row["default_minimum_g_score"] == 6.0
    assert check["measured_on_builder_sha"] == copy_row["measured_on_builder_sha"]
    assert check["census_json"] == _CENSUS_SHA256


def test_doctor_detail_omits_strike_phrases():
    for phrase in _strike_phrases():
        assert phrase not in _DOCTOR_DETAIL


def test_the_green_screen_serves_one_polymer():
    """"Suggest greener substitutes for DMF when dissolving EVOH" is a one-polymer question. The green screen refused
    it (it needed two feed polymers), and the agent rebuilt the answer from 13 other calls (2026-09-24). One polymer
    now ranks the greener solvents that dissolve it; there is nothing to keep undissolved, so no selectivity."""
    one = json.loads(green_screens.screen_green_solvent_candidates(feed_polymers=["EVOH"], target_polymer="EVOH", limit=5))["data"]
    assert one["success"] is True and one["other_polymers"] == []
    rows = one.get("candidates") or one.get("ranked_candidates") or one.get("rows")
    assert rows and all(row["selectivity_pct"] is None and row["target_solubility_pct"] >= 5.0 for row in rows)
    assert [row["g_score"] for row in rows] == sorted((row["g_score"] for row in rows), reverse=True)
    assert "higher solubility of the polymer" in one["ranking_basis"]
    assert not any("selectivity references" in warning for warning in one["warnings"])
    two = json.loads(green_screens.screen_green_solvent_candidates(feed_polymers=["EVOH", "LDPE"], target_polymer="EVOH", limit=3))["data"]
    rows = two.get("candidates") or two.get("ranked_candidates") or two.get("rows")
    assert rows and all(row["selectivity_pct"] >= 5.0 for row in rows)
    empty = json.loads(green_screens.screen_green_solvent_candidates(feed_polymers=[], target_polymer="EVOH"))["data"]
    assert empty["error_code"] == "invalid_feed"
    implied = json.loads(green_screens.screen_green_solvent_candidates(feed_polymers=["EVOH"], limit=5))["data"]
    assert implied["success"] is True and implied["target_polymer"] == "EVOH"  # one polymer is its own target
    several = json.loads(green_screens.screen_green_solvent_candidates(feed_polymers=["EVOH", "LDPE"]))["data"]
    assert several["error_code"] == "invalid_input" and "target_polymer" in several["error"]


# --- G-score coverage of the 990 grid solvents (2026-12-01). The green screen left 20 unscored and the safety card
# 22, because the card searched by the grid's short names. Six had published predictions the name/CAS lookup could
# not reach: dimethyl methylphosphonate through a catalog CAS with transposed digits (765-79-6 for 756-79-6), and
# five that the source lists under another name or with a wrong or date-converted CAS field. Each of the six source
# structures was checked against the grid entry's COSMO geometry.

_RECOVERED_G_SCORES = {
    "dimethylmethylphosphonate": ("Dimethyl Methyl Phosphonate", 4.974),
    "n-hexadecane": ("n-Hexadecane", 5.42),
    "1,8-cineole": ("Eucalyptol", 5.219),
    "camphor": ("d-Camphor", 7.219),
    "propyleneglycolmonophenylether": ("2-Phenoxy -1-Propanol", 7.929),
    "trans-2-methyl-2-butenal": ("Tiglic Aldehyde", 6.124),
}


def test_six_grid_solvents_get_their_published_g_scores_on_the_screen_and_the_card():
    for key, (published_name, g_score) in _RECOVERED_G_SCORES.items():
        screen = safety._grid_gscore(key)
        card = safety.build_safety_profile(key, include_pubchem=False)["gscore"]
        assert screen.get("name") == published_name, key
        assert screen.get("g_score") == pytest.approx(g_score, abs=5e-4), key
        assert screen["ml_predicted"] is True and card == screen, key
    assert safety._local_properties("dimethylmethylphosphonate")["cas_number"] == "756-79-6"
    assert safety._local_properties("756-79-6")["name"] == "dimethylmethylphosphonate"


def test_the_screen_and_the_card_score_the_same_grid_solvents():
    """The card missed H2S and dichloromethyl methyl ether, which the screen finds under their published names."""
    from collections import Counter

    from dissolve import thermodynamics as thermo
    counts = {"screen": Counter(), "card": Counter()}
    for key in sorted(thermo.get_available_solvents()):
        screen = safety._grid_gscore(key)
        card = safety.build_safety_profile(key, include_pubchem=False)["gscore"]
        assert bool(screen) == bool(card), key
        counts["screen"][screen.get("source")] += 1
        counts["card"][card.get("source")] += 1
    expected = {"GSK_dataset.csv": 130, "GreenSolventDB_10k.csv": 846, None: 14}
    assert counts["screen"] == counts["card"] == expected
    h2s = safety.build_safety_profile("H2S", include_pubchem=False)["gscore"]
    assert h2s["name"] == "Hydrogen Sulfide" and h2s["g_score"] == pytest.approx(5.045, abs=5e-4)
    screen = json.loads(green_screens.screen_green_solvent_candidates(**_GREEN_IDENT_QUERY))["data"]
    assert screen["excluded_missing_g_score_count"] == 14


def test_a_g_score_follows_the_name_when_two_source_rows_match(monkeypatch, tmp_path):
    """Ethanol shares its CAS number with "IMS (ethanol, denatured)", whose score is under the default floor of 6."""
    def scores():
        rows = {key: safety._local_properties(key) for key in thermo.get_available_solvents()}
        return {key: safety._gscore(str(row.get("name") or key), str(row.get("cas_number") or "")).get("g_score")
                for key, row in rows.items()}

    published = scores()
    assert [round(published[key], 3) for key in ("ethanol", "trans-dibromoethene", "methylsilane")] == [
        6.632, 5.023, 5.063]
    # The same tables with their source rows numbered from the other end.
    renumbered = tmp_path / "safety.duckdb"
    renumbered.write_bytes(safety._ASSET.read_bytes())
    with duckdb.connect(str(renumbered)) as connection:
        for table in ("gsk_safety", "green_solvent"):
            connection.execute(f"UPDATE {table} SET source_row = -source_row")
    with duckdb.connect(str(renumbered), read_only=True) as connection:
        monkeypatch.setattr(safety._LOCAL, "safety_connection", connection)
        safety._gscore_rows.cache_clear()
        try:
            other_order = scores()
        finally:
            safety._gscore_rows.cache_clear()
    # Both rows of methylsilane carry its name, so there the first in source order is served.
    assert {key for key, score in published.items() if other_order[key] != score} == {"methylsilane"}


def test_grid_solvents_without_a_published_row_for_their_structure_stay_unscored():
    """The reviewed rows reach no near name. These grid entries have no published row for the molecule the grid
    computed, or would need a choice between rows (dipentene: two limonene scores; cis-1,2-dichloroethene: only a
    trans record; dioctyl phthalate and 1,2-dibromoethane: only rows named for other compounds)."""
    for key in ("dimethylethanolamine", "1,2-propanediolmonoethylether", "isopropylpalmitate", "dipentene",
                "cis-1,2-dichloroethene", "1,2-benzenedicarboxylicaciddioctylester", "1,2-dibromoethane"):
        assert safety._grid_gscore(key) == {}, key
        assert safety.build_safety_profile(key, include_pubchem=False)["gscore"] == {}, key
    assert safety._grid_gscore("hexadecanoicacidisopropylester")["g_score"] == pytest.approx(7.381, abs=5e-4)


# --- The PubChem readers and the v3 snapshot (2026-09-25). An audit re-ran the v2 readers on the raw pull of 987
# solvents: a hyphen was read as a minus sign, the lowest value of any one source was kept, vapour-pressure and
# exposure-limit formats were missed, and EU entries for other substances were merged in. Each case below is a
# string or a solvent the v2 snapshot got wrong.

_EU = "Regulation (EC) No 1272/2008 of the European Parliament and of the Council"


def _heading_payload(*pairs):
    references = [{"ReferenceNumber": number, "SourceName": source} for number, (source, _) in enumerate(pairs, 1)]
    infos = [{"ReferenceNumber": number, "Value": {"StringWithMarkup": [{"String": text}]}}
             for number, (_, text) in enumerate(pairs, 1)]
    return {"Record": {"Reference": references, "Section": [{"Information": infos}]}}


def test_readers_parse_the_strings_that_broke_the_v2_snapshot():
    read = lambda *pairs: pubchem_readers._source_strings(_heading_payload(*pairs))  # noqa: E731
    # Nitromethane: "95-96 °F" is a range; v2 read -96 °F and stored -71 °C.
    nitromethane = read(("CAMEO", "95-96 °F"), ("HSDB", "95 °F (35 °C) (Closed Cup)"), ("ICSC", "35 °C c.c."))
    assert pubchem_readers._flash_point_reading(nitromethane)["value_c"] == pytest.approx(35.0)
    # MTBE: HSDB's own "-80 °C" is one source's value; -28 °C is confirmed by another (-14 °F = -25.6 °C).
    mtbe = read(("CAMEO", "-14 °F (USCG, 1999)"), ("HSDB", "-80 °C"), ("ICSC", "-28 °C c.c."))
    assert pubchem_readers._flash_point_reading(mtbe)["value_c"] == pytest.approx(-28.0)
    assert pubchem_readers._flash_point_reading(read(("EPA", "None (EPA, 1998)")))["nonflammable"] is True
    gas = pubchem_readers._flash_point_reading(read(("CAMEO", "Flammable gas"), ("NIOSH", "NA (Gas)")))
    assert gas["flammable_gas"] is True and gas["nonflammable"] is False and gas["value_c"] is None
    # Acetanilide: "+ or - 10 °F" is a tolerance; v2 stored an autoignition of -12 °C.
    acetanilide = pubchem_readers._autoignition_reading(read(("HSDB", "985 + or - 10 °F")))
    assert acetanilide["value_c"] == pytest.approx((985 - 32) * 5 / 9)
    # Water: PubChem's bare "[mmHg]" value is the room-temperature one, not the 100 °C one.
    water = read(("Haz-Map", "23.75 [mmHg]"), ("HSDB", "VP: 760 mm Hg at 100 °C"))
    assert pubchem_readers._vapor_pressure_reading(water)["kpa"] == pytest.approx(23.75 * 0.133322)
    # Scientific notation, which v2 read as its first number.
    assert pubchem_readers._vapor_pressure_reading(read(("HSDB", "1.6X10-7 mm Hg at 20 °C")))["kpa"] == pytest.approx(
        1.6e-7 * 0.133322)
    # Benzene: the NIOSH limit is not the first string; v2 kept a note and lost 0.1 ppm.
    benzene = read(
        ("NIOSH", "NIOSH usually recommends that occupational exposures to carcinogens be limited to the lowest "
                  "feasible concentration."),
        ("NIOSH", "Recommended Exposure Limit: 10 Hour Time-Weighted Average: 0.1 ppm"),
        ("NIOSH", "Recommended Exposure Limit: 15 Min Short-Term Exposure Limit: 1 ppm"),
    )
    assert [(item["basis"], item["ppm"]) for item in pubchem_readers._exposure_limits(benzene, "NIOSH REL")] == [
        ("10-hour TWA", 0.1), ("15-minute STEL", 1.0)]
    # Ethylene glycol: a sentence about a proposed OSHA ceiling is not a NIOSH limit.
    glycol = read(("NIOSH", "NIOSH questioned whether the OSHA PEL proposed for ethylene glycol [ceiling 50 ppm] is "
                            "adequate to protect workers from recognized health hazards."))
    assert pubchem_readers._exposure_limits(glycol, "NIOSH REL") == []


def test_ghs_leaves_out_another_substances_eu_entry_and_derives_the_signal_word():
    """Isopropanol's PubChem record carries a second EU entry, a "reaction mass" of another substance, whose eye
    damage and aquatic toxicity v2 merged in."""
    payload = {"Record": {
        "Reference": [
            {"ReferenceNumber": 1, "SourceName": _EU, "SourceID": "603-117-00-0",
             "Name": "propan-2-ol; isopropyl alcohol; isopropanol"},
            {"ReferenceNumber": 2, "SourceName": _EU, "SourceID": "607-403-00-6", "Name": "reaction mass of:..."},
        ],
        "Section": [{"TOCHeading": "GHS Classification", "Information": [
            {"ReferenceNumber": 1, "Name": "GHS Hazard Statements", "Value": {"StringWithMarkup": [
                {"String": "H225: Highly Flammable liquid and vapor [Danger Flammable liquids]"},
                {"String": "H319: Causes serious eye irritation [Warning Serious eye damage/eye irritation]"},
                {"String": "H336: May cause drowsiness or dizziness [Warning Specific target organ toxicity]"}]}},
            {"ReferenceNumber": 2, "Name": "GHS Hazard Statements", "Value": {"StringWithMarkup": [
                {"String": "H318: Causes serious eye damage [Danger Serious eye damage/eye irritation]"},
                {"String": "H400: Very toxic to aquatic life [Warning Hazardous to the aquatic environment]"}]}},
        ]}],
    }}
    ghs = pubchem_readers._compose_ghs(payload)
    assert ghs["basis_codes"] == ["H225", "H319", "H336"]
    assert ghs["signal_word"] == "Danger" and ghs["pictograms"] == ["Flammable", "Irritant"]
    assert ghs["skipped_other_substance_entries"] == [{"entry": "607-403-00-6", "name": "reaction mass of:..."}]


def test_v3_snapshot_serves_the_corrected_values():
    served = {cid: safety._snapshot_pubchem(cid) for cid in (6375, 174, 15413, 3283, 3776, 7843, 241)}
    assert served[6375]["flash_point_c"] == pytest.approx(35.0)      # nitromethane; v2 -71
    assert served[174]["flash_point_c"] == pytest.approx(111.0)      # ethylene glycol; v2 -323
    assert served[15413]["flash_point_c"] == pytest.approx(-28.0)    # MTBE; v2 -80
    assert served[3283]["autoignition_c"] == pytest.approx(160.0)    # diethyl ether; v2 -180
    codes = lambda cid: {code for text in served[cid]["ghs"]["hazard_statements"]  # noqa: E731
                         for code in pubchem_readers._GHS_CODE.findall(text)}
    assert codes(3776) == {"H225", "H319", "H336"}                    # isopropanol's own EU entry only
    assert not codes(7843) & {"H340", "H350"}                        # butane is not a carcinogen
    niosh = [item for item in served[241]["occupational_exposure_limits"] if item["authority"] == "NIOSH REL"]
    assert (niosh[0]["basis"], niosh[0]["ppm"]) == ("10-hour TWA", 0.1)   # benzene
    from dissolve import safety_snapshot
    assert safety_snapshot.check(safety._SNAPSHOT_DEFAULT) == []


def test_chem21_scores_are_stored_and_follow_the_guide_where_the_data_allow():
    """The build stores every solvent's CHEM21 scores, and answers read them. Non-flammable solvents score Safety 1
    and EU EUH019 peroxide formers get the guide's extra point: dichloromethane and THF now equal the published
    guide. The guide agreement is a floor to raise when REACH registration status arrives."""
    scores = lambda cid: (lambda c: [c["chem21_safety_score"], c["chem21_health_score"],  # noqa: E731
                                     c["chem21_environment_score"], c["chem21_default_ranking"]])(
        safety._snapshot_chem21(cid))
    assert scores(6344) == [1, 7, 7, "hazardous"]        # dichloromethane: no flash point, no flammability code
    assert scores(8028) == [6, 7, 5, "problematic"]      # THF: flash -14.5 °C gives 5, +1 for EUH019
    assert scores(962) == [1, 1, 1, "recommended"]       # water
    assert scores(174)[0] == 1                           # ethylene glycol, 7 in v2 from its misread flash point
    stored = safety.score_chem21_she("thf")
    assert stored["chem21_adjustments"]["peroxide_point"] == "applied (EU EUH019)"
    from dissolve import safety_snapshot
    agreement = safety_snapshot.guide_agreement(safety._SNAPSHOT_DEFAULT)
    assert agreement["flash_same_band"] >= 59 and agreement["flash_points"] == 62
    # 37 and 57 before the lead registrants' own records were read: their current classifications add hazards the
    # 2016 guide predates (cyclohexanone's serious eye damage, toluene's and xylene's chronic aquatic hazard).
    assert agreement["all_three_scores"] >= 36 and agreement["default_ranking"] >= 56


def test_peroxide_classes_come_from_the_sourced_lists():
    risk = lambda name: safety.build_safety_profile(name, include_pubchem=True)["peroxide_risk"]  # noqa: E731
    assert risk("2-propanol")["peroxide_former_class"] == "B"          # v2: unknown
    assert risk("tetralin")["peroxide_former_class"] == "B" and "EUH019" in risk("tetralin")["peroxide_notes"]
    assert risk("tetrahydropyran")["peroxide_former_class"] == "D"      # v2 said "not listed", against its source
    toluene = risk("toluene")
    assert toluene["peroxide_former_class"] == "not listed"
    assert "not a finding that it cannot form peroxides" in toluene["peroxide_former_label"]


def test_safety_comparison_ranks_every_candidate_with_ties_and_missing_scores_last():
    """Validation 2026-09-25: asked to rank solvents by safety, the agent ranked them itself. It broke a three-way
    CHEM21 tie silently, stated one criterion while its table followed another, and ranked only the first page of a
    screen. The tool now ranks by a named criterion over every candidate."""
    candidates = [{"solvent_name": "dichloromethane"}, {"solvent_name": "ethanol", "operating_temp_c": 25.0},
                  {"solvent_name": "CPME"}, {"solvent_name": "ethanol", "operating_temp_c": 40.0}]
    out = json.loads(safety.compare_solvent_safety_at_conditions(
        candidates=candidates, rank_by="chem21", limit=2))["data"]
    ranking = out["ranking"]
    assert out["ranked_total"] == 4 and len(out["comparison_rows"]) == 2
    assert [entry["rank"] for entry in ranking] == [1, 1, 3, None]       # ethanol twice ties, CPME has no score
    assert [entry["tied"] for entry in ranking] == [True, True, False, False]
    assert ranking[2]["solvent"] == "Dichloromethane" and ranking[2]["chem21_default_ranking"] == "hazardous"
    assert ranking[3]["missing"] == "CHEM21 score"
    greener = json.loads(safety.compare_solvent_safety_at_conditions(
        candidates=[{"solvent_name": name} for name in ("dipentene", "acetone", "ethanol")], rank_by="g_score"))["data"]
    assert [entry["solvent"] for entry in greener["ranking"]][:2] == ["Ethanol", "Acetone"]
    assert greener["ranking"][-1]["rank"] is None and greener["ranking"][-1]["missing"] == "G score"
    refused = json.loads(safety.compare_solvent_safety_at_conditions(
        candidates=[{"solvent_name": "ethanol"}], rank_by="toxicity"))["data"]
    assert refused["error_code"] == "invalid_rank_by"


def test_hazard_statements_read_every_lead_registrant_record_for_the_substance_itself():
    """The EU classification read only a lead dossier's first GHS record. In 76 dossiers that record is the Annex VI
    entry alone, so dichloromethane was served as 'suspected of causing cancer' only and o-xylene without its
    aspiration hazard. Now every record for the substance itself counts, and a record for a special grade is left out
    (toluene's '>= 0.1 % benzene' commercial grade would add carcinogenicity and mutagenicity)."""
    codes = lambda cid: {code for text in safety._snapshot_pubchem(cid)["ghs"]["hazard_statements"]  # noqa: E731
                         for code in pubchem_readers._GHS_CODE.findall(text)}
    assert codes(6344) == {"H315", "H319", "H336", "H351"}                  # dichloromethane
    assert {"H304", "H319", "H335"} <= codes(7237)                          # o-xylene
    assert "H318" in codes(7967) and safety._snapshot_pubchem(7967)["ghs"]["signal_word"] == "Danger"  # cyclohexanone
    assert not {"H340", "H350"} & codes(1140)                               # toluene
    from dissolve import safety_snapshot
    rows = {row["cid"]: row for row in json.loads(safety_snapshot.EU_CLASSIFICATION.read_text())["rows"]}
    assert rows[1140]["lead_records_left_out"] == [
        "003 | Toluene (commercial grade) self-classification (>= 0.1% Benzene)"]
    assert rows[6344]["code_sources"]["H336"] == "lead REACH registrant"


def test_a_closed_cup_flash_point_may_lower_the_reading_never_raise_it():
    """Acetonitrile read 5.6 °C from four open-cup sources against ICSC's standard 2 °C closed cup. A closed-cup rule
    that could also raise values picked mislabelled ones (2-methyl-2-butanol 19 -> 67 °C), so it only lowers."""
    assert safety._snapshot_pubchem(6342)["flash_point_c"] == 2.0
    reading = pubchem_readers._flash_point_reading([
        ("ILO-WHO International Chemical Safety Cards (ICSCs)", "2 °C c.c."),
        ("Hazardous Substances Data Bank (HSDB)", "42 °F (6 °C) (Open Cup)"),
        ("OSHA", "42 °F (open cup)"),
    ])
    assert reading["value_c"] == 2.0 and reading["basis"].startswith("closed cup (ILO-WHO")
    higher = pubchem_readers._flash_point_reading([
        ("ILO-WHO International Chemical Safety Cards (ICSCs)", "67 °C c.c."),
        ("Hazardous Substances Data Bank (HSDB)", "19 °C"), ("Haz-Map", "19.4 °C"),
    ])
    assert higher["value_c"] == 19.0


def test_abbreviations_and_spelled_out_names_find_their_solvent():
    """"Is NMP safe to use?" got "DISSOLVE has no safety values for NMP": the record is filed as
    "N-Methyl-2-Pyrrolidone (NMP)" and neither "NMP" nor "N-methyl-2-pyrrolidone" reached it."""
    from dissolve import thermodynamics as thermo
    for name in ("NMP", "N-methyl-2-pyrrolidone"):
        assert thermo.resolve_solvent(name) == "n-methyl-2-pyrrolidinone"
        assert safety._local_properties(name)["cas_number"] == "872-50-4"
    assert thermo.resolve_solvent("MIBK") == "4-methyl-2-pentanone"
    assert thermo.resolve_solvent("DM") is None          # a data annotation, not a name
    card = safety.build_safety_profile("NMP", include_pubchem=True)
    assert card["chem21_default_ranking"] == "hazardous"  # as the published CHEM21 guide ranks NMP


def test_hazard_statements_follow_each_solvents_own_eu_classification():
    """The hazard-source investigation (2026-09-25) found PubChem files other substances' entries under a solvent's
    compound: formic acid carried "fatal if swallowed/inhaled" from a thallium formate notification, water "irritant"
    from a polymer entry, and propylene glycol "Danger" from Japan's list against the EU's "not classified". The
    snapshot now serves each solvent's own EU classification, with REACH status for CHEM21."""
    codes = lambda cid: {code for text in safety._snapshot_pubchem(cid)["ghs"]["hazard_statements"]  # noqa: E731
                         for code in pubchem_readers._GHS_CODE.findall(text)}
    assert codes(284) == {"H226", "H290", "H302", "H314", "H318", "H331"}   # formic acid: its harmonised entry
    assert codes(962) == set() and safety._snapshot_pubchem(962)["ghs"]["signal_word"] is None   # water
    assert codes(1030) == set()                                              # propylene glycol: not classified
    # butane: its "containing >= 0.1 % butadiene" entry is not it; H280 is its registrant's record for the pure grade
    assert codes(7843) == {"H220", "H280"}
    ethanol = safety._snapshot_pubchem(702)
    assert ethanol["eu_code_sources"] == {"H225": "EU harmonised (CLP Annex VI)", "H319": "lead REACH registrant"}
    stored = safety._snapshot_chem21(702)
    # Registered and without an environmental statement, ethanol gets its boiling-point band (3), not the untested 5:
    # 4/3/3 recommended, the published CHEM21 guide's scores.
    assert [stored[key] for key in ("chem21_safety_score", "chem21_health_score", "chem21_environment_score",
                                    "chem21_default_ranking")] == [4, 3, 3, "recommended"]


def test_ranked_routes_carry_each_step_temperature_and_the_capped_flag():
    """A route ranking named only each route's peak temperature, so four of five routes were given without step
    temperatures, and whether every route depends on a capped 100 wt% value was left to the model to remember."""
    route = {"sequence": ["EVOH", "LDPE"], "solvent_mapping": {}, "complete": True, "steps": [
        {"dissolved_polymer": "EVOH", "solvent": "Triethylamine", "temperature_c": 25.0, "is_clipped": True,
         "chem21_safety_score": 5, "chem21_health_score": 7, "chem21_environment_score": 3},
        {"dissolved_polymer": "LDPE", "solvent": "Dodecane", "temperature_c": 145.0, "is_clipped": False,
         "chem21_safety_score": 1, "chem21_health_score": 2, "chem21_environment_score": 7},
    ]}
    point = tea._planner_route_point(route, handle="h", original_rank=1, new_rank=1,
                                     objective="max_stage_chem21_worst", x_metric=None, y_metric=None)
    assert [(step["dissolves"], step["temperature_c"]) for step in point["route_steps"]] == [
        ("EVOH", 25.0), ("LDPE", 145.0)]
    assert point["depends_on_clipped_value"] is True
    assert separation._ranked_path_index([route])[0]["depends_on_clipped_value"] is True


def test_a_route_ranking_s_steps_can_be_passed_to_the_substitution_screen_unchanged():
    # rank_landscape and the planner list a route's steps as route_steps with the polymer under "dissolves"; an agent
    # passing them on to the substitution screen was refused with "Invalid route step 1." and no reason (twice in two
    # live runs of the Figure 7 query), so the substitution never ran.
    route = {"steps": [
        {"dissolved_polymer": "PS", "solvent": "2,3-Dihydropyran", "temperature_c": 85.0},
        {"dissolved_polymer": "HDPE", "solvent": "Octane", "temperature_c": 120.0},
    ]}
    steps = separation.route_step_summary(route)["route_steps"]
    assert steps[0]["dissolves"] == "PS" and "dissolved_polymer" not in steps[0]
    query = dict(feed_polymers=["PS", "HDPE", "PET"], temperature_max_c=120, metric="chem21", include_pubchem=False)
    passed_on = parse_tool_result(green_screens.screen_route_solvent_substitutions(route_steps=steps, **query))
    named = parse_tool_result(green_screens.screen_route_solvent_substitutions(route_steps=route["steps"], **query))
    assert passed_on["data"]["success"] is True
    assert passed_on["data"]["recommended_route"] == named["data"]["recommended_route"]

    bad = parse_tool_result(green_screens.screen_route_solvent_substitutions(
        route_steps=[{"stage": "PS", "solvent": "2,3-Dihydropyran", "temperature_c": 85.0}], **query))
    assert bad["data"]["error_code"] == "invalid_route_step"
    assert "dissolved_polymer" in bad["data"]["error"] and "missing" in bad["data"]["error"]


def test_a_substitution_keeps_the_planner_s_retained_polymer_limit():
    # A route planned with every polymer left behind at or below 3 wt% (THF 60 C, octane 120 C for PS/HDPE/PET) was
    # given replacements that broke that limit: cyclopentanone at 115 C left HDPE 8.1 wt% dissolved (CHEM21) and
    # n-butyl acetate at 110 C left it 5.1 wt% (G-score). The screen now applies the planner's limit by default.
    steps = [{"dissolved_polymer": "PS", "solvent": "Tetrahydrofuran (THF)", "temperature_c": 60.0},
             {"dissolved_polymer": "HDPE", "solvent": "Octane", "temperature_c": 120.0}]
    query = dict(feed_polymers=["PS", "HDPE", "PET"], route_steps=steps, temperature_max_c=120, include_pubchem=False)
    for metric in ("chem21", "g_score"):
        data = parse_tool_result(green_screens.screen_route_solvent_substitutions(metric=metric, **query))["data"]
        assert data["max_retained_pct"] == 3.0
        assert data["candidate_substitutions"]
        assert all(c["max_off_target_solubility_pct"] <= 3.0 for c in data["candidate_substitutions"])
        loose = parse_tool_result(green_screens.screen_route_solvent_substitutions(metric=metric, max_retained_pct=None, **query))["data"]
        assert any(c["max_off_target_solubility_pct"] > 3.0 for c in loose["candidate_substitutions"])
    bad = parse_tool_result(green_screens.screen_route_solvent_substitutions(max_retained_pct=-1, **query))["data"]
    assert bad["error_code"] == "invalid_max_retained_pct"


@pytest.mark.parametrize("metric", ["g_score", "chem21"])
def test_a_substitution_leaves_out_every_solvent_past_the_retained_limit(metric):
    # Fewer than 12 solvents keep LDPE at or below the limit beside HDPE, so the shortlist also holds some that do not.
    query = dict(feed_polymers=["HDPE", "LDPE"], metric=metric, include_pubchem=False,
                 route_steps=[{"dissolved_polymer": "HDPE", "solvent": "octane", "temperature_c": 110}])
    data = parse_tool_result(green_screens.screen_route_solvent_substitutions(**query))["data"]
    assert data["candidate_substitutions"] == [] and data["recommended_substitution"] is None
    assert data["route_update_status"] == "unchanged"
    loose = parse_tool_result(green_screens.screen_route_solvent_substitutions(max_retained_pct=20, **query))["data"]
    assert loose["candidate_substitutions"]
    assert all(row["max_off_target_solubility_pct"] <= 20 for row in loose["candidate_substitutions"])


def test_a_green_screen_leaves_out_chlorinated_solvents_that_have_no_g_score():
    def screen(**request):
        answer = parse_tool_result(green_screens.screen_green_solvent_candidates(
            feed_polymers=["NYLON66"], limit=10, metric="chem21", **request))
        return answer["data"], answer["display"]

    # The structure comes with the G-score, and these four solvents have none.
    without = {"1,4-dichloro-2-butyne", "chloroiodomethane", "Chloromethacetate", "1,2-Dichloroethylene (Cis)"}
    data, display = screen()
    assert without <= set(data["excluded_chlorinated"]) and "non-chlorinated" in display
    assert not any(row["contains_chlorine"] for row in data["ranked_candidates"])
    assert data["excluded_missing_g_score_count"] == 0  # a CHEM21 screen asks for no G-score
    data, display = screen(exclude_chlorinated=False)
    assert {row["solvent"]: row["contains_chlorine"] for row in data["ranked_candidates"]}["1,4-dichloro-2-butyne"]
    assert data["excluded_chlorinated"] == [] and "non-chlorinated" not in display
    # The name is asked when there is no structure. Where there is one, no name says chlorine without it.
    for solvent in thermo.get_available_solvents():
        structure = safety._grid_gscore(solvent).get("smiles")
        if structure and "chlor" in thermo.canonical_solvent_name(solvent).casefold():
            assert "Cl" in structure, solvent


def test_a_g_score_change_or_a_gap_of_zero_is_a_value():
    def substitutes(**request):
        with thermo.bind_query_solvent_scope("common"):
            return parse_tool_result(green_screens.screen_route_solvent_substitutions(
                require_atmospheric=False, include_pubchem=False, **request))["data"]

    data = substitutes(feed_polymers=["HDPE", "NYLON66"], min_selectivity_retention_fraction=0.01, route_steps=[
        {"dissolved_polymer": "HDPE", "solvent": "dodecane", "temperature_c": 60}])
    changes = {row["solvent"]: row["g_score_change"] for row in data["candidate_substitutions"]}
    assert changes["Octane"] == 0 and changes["Dipentene (Dl-Limonene)"] is None
    assert list(changes)[-5:] == [  # an equal score before the lower ones, an unknown one last
        "Octane", "Cyclohexane", "1,8-Cineole (Eucalyptol)", "Hexane", "Dipentene (Dl-Limonene)"]
    # The stage dissolves less PC than PVC, so a solvent that dissolves both completely keeps more than its gap.
    data = substitutes(feed_polymers=["PC", "PS", "PVC"], max_retained_pct=None, min_selectivity_retention_fraction=0.3,
                       route_steps=[{"dissolved_polymer": "PC", "solvent": "methylacetate", "temperature_c": 160}])
    assert data["minimum_comparable_selectivity_points"] < 0
    assert {row["solvent"]: row["selectivity_pct"] for row in data["candidate_substitutions"]}[
        "Tetrahydrofuran (THF)"] == 0


def test_a_comparison_and_a_route_substitution_order_the_heating_risks_alike():
    # Fumaronitrile has no flash point on record: "incomplete" may hide a high risk, "low" does not.
    data = parse_tool_result(safety.compare_solvent_safety_at_conditions([
        {"solvent_name": "Benzyl Chloride", "operating_temp_c": 25},
        {"solvent_name": "Fumaronitrile", "operating_temp_c": 25}]))["data"]
    assert [row["heating_risk_level"] for row in data["comparison_rows"]] == ["low", "incomplete"]
    assert data["highest_heating_risk_level"] == "incomplete"
    assert data["highest_heating_risk_solvents"] == ["Fumaronitrile"]
    low, incomplete = data["comparison_rows"]
    assert green_screens._safety_priority(incomplete) > green_screens._safety_priority(low)


@pytest.mark.parametrize("scope, solvent, recommended, no_higher", [
    ("all", "toluene", "Undecane", True),    # a lower CHEM21 score, and a lower G-score than toluene
    ("common", "p-xylene", None, False),     # no lower CHEM21 score, but di-isobutyl ketone has a higher G-score
])
def test_a_chem21_substitution_says_whether_a_higher_g_score_exists(scope, solvent, recommended, no_higher):
    with thermo.bind_query_solvent_scope(scope):
        data = parse_tool_result(green_screens.screen_route_solvent_substitutions(
            feed_polymers=["LDPE", "EVOH"], metric="chem21", include_pubchem=False,
            route_steps=[{"dissolved_polymer": "LDPE", "solvent": solvent, "temperature_c": 110}]))["data"]
    assert (data["recommended_substitution"] or {}).get("solvent") == recommended
    assert data["no_higher_g_score_comparable_substitution"] is no_higher
    assert any((row["g_score_change"] or 0) > 0 for row in data["candidate_substitutions"]) is not no_higher
