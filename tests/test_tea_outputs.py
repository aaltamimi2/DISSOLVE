"""The whole answer of every TEA and waste-pathway tool, over fixed questions, compared with a recorded one.

A stand-in engine replaces the live one, so the answers depend only on this package and its data. The fixture keeps one
digest per answer and, over all the answers on one subject, one digest per field (and of the order of the keys), so a
failure names the answers and the fields that moved. Numbers are compared to nine significant digits, so that another
machine's last bit is not a difference.

An intended change is recorded with DISSOLVE_RECORD_TEA_OUTPUTS=1, and then the diff of the fixture shows its reach.
"""
import copy
import functools
import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from dissolve import tea, tea_ranking, tea_tornado, tea_worker, waste_pathway, waste_pathway_data
from dissolve.session import bind_tool_session, new_session, store_handle
import standin_tea

tea_engine = standin_tea.tea_engine  # every test here runs with it: TEA works, and only a planned simulation starts

RECORDED = Path(__file__).parent / "fixtures" / "tea_outputs.v1.json"
CAMPAIGN = "ef62efb3a708d782ce58cac3295cc9de71b0a7e8d076f6ca79f1ba5830a29636"
NEW_EVERY_TIME = {"seconds", "simulation_seconds", "wall_seconds", "handle"}


# --- the stand-in simulation: every number depends on the whole configuration

def _simulated(config, timeout):
    asked = {name: value for name, value in config.items() if name != "_live_provenance_expectations"}
    number = int(hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()[:8], 16)
    share = number / 16**8  # 0 to 1
    if config.get("_job") == "shredder":
        return {
            "success": True, "job": "shredder", "lca": {"gwp_kg_co2e_per_kg": 0.2 + share},
            "tea": {"msp_usd_per_kg": 0.1 + share, "tci_usd": 3e6 * (1 + share), "aoc_usd_per_yr": 1e6 * (1 + share)},
            "operations": {"total_energy_mj_per_kg": 0.5 + share, "annual_throughput_kg": 8e6,
                           "electricity_mj_per_yr": 5e6 * (1 + share)},
        }
    records = tea._records()
    result = copy.deepcopy(records[number % len(records)]["result"])
    result.update(success=True, solvent=config["solvent"], target_plastic=config["target_plastic"])
    result["tea"] = {**(result.get("tea") or {}), "msp_usd_per_kg": 1.3 + share, "tci_usd": 2e7 * (1 + share),
                     "aoc_usd_per_yr": 1e6 * (1 + share)}
    result["lca"] = {**(result.get("lca") or {}), "gwp_kg_co2e_per_kg": 0.4 + share}
    return result


def _failed(config, timeout):
    return {"success": False, "error_type": "timeout", "error": "BioSTEAM subprocess timed out"}


def _priceless(config, timeout):
    result = _simulated(config, timeout)
    result["tea"]["msp_usd_per_kg"] = None
    return result


# --- the questions

def _plant(record_label, **change):
    config = next(record["config"] for record in tea._records() if record["label"] == record_label)
    return {**{public: config[internal] for internal, public in tea._DESIGN_POINT_PUBLIC_FIELDS}, **change}


def _evaluate(**args):
    return tea.evaluate_process(mode="evaluate", **args)


def _stored_plants(engine):
    for record in tea._records():
        yield record["label"], _evaluate(process_config=_plant(record["label"]))


def _evaluated_plants(engine):
    trio = [_plant(label, label=label) for label in ("ldpe-route-c1", "ldpe-dissolution-low", "evoh-route-c2")]
    basis = _plant("ldpe-route-c1")
    screened = {name: basis.pop(name) for name in ("target_polymer", "solvent", "dissolution_temperature_c")}
    shortlist = {"source": "explicit", "items": [screened, {**screened, "dissolution_temperature_c": 105.0}]}
    new = _plant("ldpe-route-c1", irr=0.12)
    yield "three stored", _evaluate(process_configs=trio)
    yield "shortlist", _evaluate(screening_shortlist=shortlist, held_process_basis=basis, confirm_live_tea=True)
    yield "incomplete", _evaluate(process_config=screened)
    yield "unconfirmed", _evaluate(process_config=new)
    yield "live", _evaluate(process_config=new, confirm_live_tea=True)
    yield "live, C2 plant with switches", _evaluate(confirm_live_tea=True, process_config=_plant(
        "evoh-route-c2", sell_leftover_plastic=True, precipitation_configuration="solvent mixing"))
    engine.run = _failed
    yield "failed", _evaluate(process_config=new, confirm_live_tea=True)
    yield "one stored, one failed", _evaluate(process_configs=[*trio[:1], new], confirm_live_tea=True)
    engine.run = _priceless
    yield "no price", _evaluate(process_config=new, confirm_live_tea=True)


def _looked_up_records(engine):
    for name, asked in {
        "LDPE": {"target_polymer": "LDPE"},
        "EVOH": {"target_polymer": "EVOH"},
        "no such polymer": {"target_polymer": "PET"},
        "one case": {"target_polymer": "LDPE", "energy_cases": ["C2"], "requested_metrics": ["msp", "gwp", "energy"]},
        "price axis": {"target_polymer": "EVOH", "sensitivity_axes": ["solvent_price"]},
        "grouped": {"target_polymer": "LDPE", "record_form": "grouped_comparison"},
        "campaigns": {"source": "campaign"},
        "campaign": {"source": "campaign", "campaign_fingerprint": CAMPAIGN, "target_polymer": "LDPE"},
    }.items():
        yield name, tea.evaluate_process(mode="lookup", lookup_filter=asked)


def _sensitivities(engine):
    def sweep(label="ldpe-route-c1", **args):
        return tea.evaluate_process(mode="sensitivity", process_config=_plant(label), **args)

    for label in ("ldpe-route-c1", "evoh-route-c1"):
        for parameter in ("solvent_price", "dissolution_temperature_c", "processing_capacity"):
            yield f"{label} {parameter}", sweep(label, parameter=parameter)
    yield "unconfirmed", sweep(parameter="solvent_price", values=[0.5, 2.5])
    yield "live", sweep(parameter="solvent_price", values=[0.5, 2.5], confirm_live_tea=True)
    yield "tornado of GWP", sweep(parameter="solvent_price", metric="gwp_kg_co2e_per_kg", analysis_mode="tornado")
    yield "uncertainty", sweep(parameter="solvent_price", analysis_mode="uncertainty")
    engine.run = _failed
    yield "failed", sweep(parameter="solvent_price", values=[0.5, 2.5], confirm_live_tea=True)


def _step(polymer, solvent, temperature_c):
    return {"dissolved_polymer": polymer, "solvent": solvent, "temperature_c": temperature_c}


def _plan(*routes, feed):
    """What plan_multistage_separation stores: its routes, best first, and the feed."""
    ranked = []
    for rank, steps in enumerate(routes, 1):
        sequence = [step["dissolved_polymer"] for step in steps if "dissolved_polymer" in step]
        ranked.append({"rank": rank, "complete": True, "steps": steps, "final_residue": "PP", "sequence": sequence})
    best = ranked[0]
    return {"success": True, "complete": True, "steps": best["steps"], "final_residue": "PP", "breadth": 3,
            "best_sequence": best["sequence"], "feed_mass_fractions": feed, "top_k_sequences": ranked}


def _with_handle(tool, data, question):
    session = new_session()
    with bind_tool_session(session):
        return question(store_handle(session, tool=tool, source_basis="cosmo_rs_grid", data=data))


def _costed_routes(engine):
    stored = next(record["config"] for record in tea._records() if record["label"] == "ldpe-route-c1")
    share = stored["target_plastic_percent"] / 100.0
    first = _step("LDPE", stored["solvent"], stored["dissolution_temperature_c"])
    one = _plan([first], feed={"LDPE": share, "PP": 1.0 - share})
    two = _plan([first, _step("EVOH", "Ethylene glycol", 120.0)], feed={"LDPE": 0.5, "EVOH": 0.3, "PP": 0.2})
    washed = _plan([{"solvent": "acetone", "temperature_c": 25.0, "step_kind": "wash"}, first],
                   feed={"LDPE": share, "PP": 1.0 - share})
    plant = {"processing_capacity_mt_per_yr": stored["processing_capacity"],
             "precipitation_temperature_c": stored["precipitation_temperature_c"], "energy_case": "C1"}

    def cost(plan, **args):
        return _with_handle("plan_multistage_separation", plan,
                            lambda handle: tea.evaluate_process(mode="route", handle=handle, **{**plant, **args}))

    yield "stored", cost(one)
    yield "stored, named metrics and quality", cost(
        one, requested_metrics=["msp", "gwp"], product_quality_intent="film")
    yield "two stages, unconfirmed", cost(two)
    yield "two stages, live", cost(two, confirm_live_tea=True)
    yield "wash", cost(washed)
    yield "other feed", cost(one, feed_polymers=["PET", "PP"], requested_metrics=["msp"])
    yield "other feed at two scales", cost(one, feed_polymers=["PET"], comparison_capacities_mt_per_yr=[40000.0])
    yield "by value", cost(one, requested_product_count=1, product_selection_basis="highest_value")
    yield "of a product tonnage", cost(one, processing_capacity_mt_per_yr=None, product_capacity_mt_per_yr=5000.0)
    yield "as variants", cost(one, compare_route_variants=True)
    engine.run = _failed
    yield "failed", cost(two, confirm_live_tea=True)
    yield "estimated", cost(two, confirm_live_tea=True, allow_screening_estimate=True)
    yield "estimated at two scales", cost(one, comparison_capacities_mt_per_yr=[40000.0], allow_screening_estimate=True)


def _rankings(engine):
    three = json.loads(_evaluate(process_configs=[
        _plant(label, label=label) for label in ("ldpe-route-c1", "ldpe-dissolution-low", "evoh-route-c2")]))["data"]
    yield "evaluated plants", _with_handle("evaluate_process", three, lambda handle: tea.rank_landscape(handle=handle))
    yield "campaigns", tea.rank_landscape()
    yield "campaign", tea.rank_landscape(campaign_fingerprint=CAMPAIGN)
    yield "campaign by price", tea.rank_landscape(
        campaign_fingerprint=CAMPAIGN, target_polymer=["LDPE", "EVOH"], polymer_grouping="mixed_polymer",
        operation="sort")
    yield "campaign, other plant", tea.rank_landscape(
        campaign_fingerprint=CAMPAIGN, target_polymer="LDPE", process_config=_plant("ldpe-route-c1"))
    ldpe, evoh = _step("LDPE", "Toluene", 100.0), _step("EVOH", "Ethylene glycol", 120.0)
    plan = _plan([ldpe, evoh], [evoh, ldpe], [_step("LDPE", "naphthalene", 110.0), evoh],
                 feed={"LDPE": 0.5, "EVOH": 0.3, "PP": 0.2})
    for objective in (*tea._PLANNER_SORT_OBJECTIVES, "lowest_msp"):
        ranked_by = functools.partial(
            tea.rank_landscape, source="planner_routes", operation="sort", objective=objective)
        yield f"routes by {objective}", _with_handle(
            "plan_multistage_separation", plan, lambda handle, ranked_by=ranked_by: ranked_by(handle=handle))


def _tornadoes(engine):
    yield "unconfirmed", tea_tornado.tea_tornado("LDPE", "Toluene")
    yield "default", tea_tornado.tea_tornado("LDPE", "Toluene", confirm_live_tea=True)
    yield "chosen", tea_tornado.tea_tornado(
        "EVOH", "Ethylene glycol", parameters=["irr", "operating_days"], ranges={"irr": [0.05, 0.2]},
        relative_range=0.1, metrics=["tci_usd", "total_energy_mj_per_kg"], target_mass_percent=20.0, energy_case="C2",
        confirm_live_tea=True)
    engine.run = _failed
    yield "failed", tea_tornado.tea_tornado("LDPE", "Toluene", parameters=["maintenance"], confirm_live_tea=True)


def _pathways(engine):
    asked = {"feed_mass_fractions": {"LDPE": 0.6, "PET": 0.2, "NYLON6": 0.1, "EVOH": 0.1}, "feed_tonnes_per_year": 8000,
             "solvents": ["toluene", "ethylene glycol", "propylene glycol", "dmso"]}

    def pathway(**change):
        return waste_pathway.optimize_waste_pathway(**{**asked, **change})

    yield "unconfirmed", pathway()
    yield "by profit", pathway(confirm_live_tea=True)
    yield "by emissions, again", pathway(objective="min_emissions")
    yield "by circularity", pathway(objective="max_circularity")
    for pareto in ("emissions_vs_profit", "circularity_vs_profit", "emissions_vs_circularity"):
        yield pareto, pathway(pareto=pareto)
    yield "every option", pathway(
        confirm_live_tea=True, max_washes=1, max_solvents_per_stage=1, location_scenario="B", energy_case="C2",
        polymer_prices_usd_per_t={"LDPE": 900}, min_solubility_pct=5.0, max_retained_pct=5.0,
        shared_plant_capacity_mt_per_yr=20000, downstream_distances_mile={"incineration": 20},
        residual_resale_price_fraction=0.5, avoid_danger_solvents=True, include_shredder=False,
        later_wash_labor_fraction=0.5, later_wash_shared_capital_fraction=0.2)
    yield "no wash", pathway(max_washes=0)
    yield "resale", pathway(feed_mass_fractions={"LDPE": 0.9, "EVOH": 0.1}, confirm_live_tea=True)
    engine.run = _failed
    yield "failed", pathway(feed_tonnes_per_year=9000, confirm_live_tea=True)


QUESTIONS = {
    "every stored plant": _stored_plants, "evaluated plants": _evaluated_plants,
    "looked-up records": _looked_up_records, "sensitivities": _sensitivities, "costed routes": _costed_routes,
    "rankings": _rankings, "tornadoes": _tornadoes, "pathways": _pathways,
}


# --- the comparison

def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:10]


def _settled(value, name=""):
    """The value without what is allowed to differ between two runs of the same code."""
    if name in NEW_EVERY_TIME and value is not None:
        return name
    if isinstance(value, float):
        return float(f"{value:.9g}")
    if isinstance(value, list):
        return [_settled(item) for item in value]
    if isinstance(value, dict):
        items = sorted(value.items()) if name == "field_origin" else value.items()  # its order is not settled
        return {key: _settled(item, key) for key, item in items}
    return value


def _fields(answer: str, replaced: dict[str, str]) -> dict:
    """The digest of every field of one answer, two levels deep; a field of a list is that field of all its items."""
    for text, name in replaced.items():
        answer = answer.replace(text, name)
    answer = re.sub(r"(pathways|tornado)_\d{8}T\d+Z", r"\1_TIME", answer)
    envelope = _settled(json.loads(answer))
    out = {"display": envelope["display"], "keys": [*envelope["data"]]}
    for name, value in envelope["data"].items():
        items = value if isinstance(value, list) else [value]
        if items and all(isinstance(item, dict) for item in items):
            out[f"{name} (keys)"] = [[*item] for item in items]
            for inner in dict.fromkeys(key for item in items for key in item):
                out[f"{name}.{inner}"] = [item.get(inner, "absent") for item in items]
        else:
            out[name] = value
    return out


def _answered(engine, subject: str, tmp_path: Path) -> dict[str, dict[str, str]]:
    """One digest per answer, and one per field over all the answers."""
    engine.run = _simulated
    waste_pathway_data.clear_stage_rows()
    waste_pathway_data.clear_shredder_rows()
    worker = Path(tea_worker.__file__).resolve()
    replaced = {str(tmp_path): "TMP", str(engine.plastics): "PLASTICS", str(engine.python): "PYTHON",
                str(worker): "WORKER", hashlib.sha256(worker.read_bytes()).hexdigest(): "WORKER-SHA256",
                engine.model_sha256: engine.shipped_model_sha256}
    answers = {name: _fields(answer, replaced) for name, answer in QUESTIONS[subject](engine)}
    fields = sorted({field for answer in answers.values() for field in answer})
    return {
        "answers": {name: _digest(answer) for name, answer in answers.items()},
        "fields": {field: _digest([answer.get(field, "absent") for answer in answers.values()]) for field in fields},
    }


@pytest.mark.parametrize("subject", QUESTIONS)
def test_every_answer_is_the_recorded_one(tea_engine, tmp_path, monkeypatch, subject):
    for name in (tea_ranking.REGISTRY_ENV, waste_pathway_data.LIVE_RUN_LIMIT_ENV, "DISSOLVE_PATHWAY_FIGURES"):
        monkeypatch.delenv(name, raising=False)
    now = _answered(tea_engine, subject, tmp_path)
    recorded = json.loads(RECORDED.read_text(encoding="utf-8")) if RECORDED.exists() else {}
    if os.environ.get("DISSOLVE_RECORD_TEA_OUTPUTS"):
        recorded[subject] = now
        RECORDED.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        pytest.skip("recorded, not compared")

    def moved(part):
        before, after = recorded[subject][part], now[part]
        return sorted(name for name in {*before, *after} if before.get(name) != after.get(name))

    assert (moved("answers"), moved("fields")) == ([], []), "answers and fields that differ from the recorded ones"
