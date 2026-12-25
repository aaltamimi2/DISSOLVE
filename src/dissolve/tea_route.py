"""A separation route as plants to cost: its feed, its stages, and the answer built from their results."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence

from . import tea_polymer_parameters
from . import thermodynamics as thermo
from .tea_handles import _tea_route_step_kind, _wash_not_derived
from .tea_live import live_engine_status
from .tea_process_config import (
    _expand_polymers, _resolve_polymer, _scenario_config, _stored_route_named_remainder,
)
from .tea_records import (
    _cache_index, _cached_target_polymers, _config_key, _provenance, _public_design_point, _record_for_pair, _records,
)
from .tea_results import _comparison_metric_units, _lca_coverage_gaps, _process_details
from .tea_schema import (
    _DESIGN_POINT_PUBLIC_FIELDS, _ENERGY_CASES, _REQUESTED_METRIC_ALIASES, _MissingScenarioBasis, _ScenarioInputError,
    _energy_case_token, _finite, _key,
)
from .thermodynamics import _InputError


# --- tea_contracts: Closed registry vocabulary for admitted TEA/LCA record selection.

def route_evidence_signature(route: Any) -> str | None:
    """Return the canonical identity used to bind route-derived evidence."""
    if not isinstance(route, dict) or not route:
        return None
    canonical = json.dumps(route, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


_REFERENCE_DESIGN_POINT_ROLE = "context_only_not_route_cost_or_ranking"


def _design_point_value_equal(field: str, left: Any, right: Any) -> bool:
    if field in {"target_plastic", "solvent"}:
        return _key(left) == _key(right)
    if field == "energy_case":
        return str(left or "").upper() == str(right or "").upper()
    try:
        return math.isclose(
            float(left), float(right), rel_tol=0, abs_tol=1e-9,
        )
    except (TypeError, ValueError):
        return left == right


def _reference_design_point_contract(
    requested_config: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Disclose same-pair cache rows without substituting their coordinates."""
    if _cache_index().get(_config_key(requested_config)) is not None:
        return None
    pair_records = [
        record for record in _records()
        if _key(record["config"].get("target_plastic"))
        == _key(requested_config.get("target_plastic"))
        and _key(record["config"].get("solvent"))
        == _key(requested_config.get("solvent"))
    ]
    if not pair_records:
        return None

    references = []
    differences = []
    for record in pair_records:
        record_id = str(record.get("label") or "")
        reference_config = record["config"]
        differing_fields = []
        for internal, public in _DESIGN_POINT_PUBLIC_FIELDS:
            requested_value = requested_config.get(internal)
            reference_value = reference_config.get(internal)
            if _design_point_value_equal(
                internal, requested_value, reference_value,
            ):
                continue
            differing_fields.append(public)
        if not differing_fields:
            continue
        references.append(_public_design_point(
            reference_config, record_id=record_id,
        ))
        differences.append({
            "reference_record_id": record_id,
            "differing_fields": differing_fields,
        })

    if not references:
        return None
    default_record = _record_for_pair(
        str(requested_config.get("target_plastic") or ""),
        str(requested_config.get("solvent") or ""),
    )
    default_record_id = str((default_record or {}).get("label") or "")
    order = sorted(
        range(len(references)),
        key=lambda index: (
            len(differences[index]["differing_fields"]),
            differences[index]["reference_record_id"] != default_record_id,
            differences[index]["reference_record_id"],
        ),
    )
    references = [references[index] for index in order]
    differences = [differences[index] for index in order]
    return {
        "requested_stage_basis": _public_design_point(requested_config),
        "available_reference_design_points": references,
        "basis_differences": differences,
        "example_reference_design_point": references[0],
    }


def _composition(
    values: dict[str, float], *, resolve_polymers: bool = True,
) -> dict[str, float]:
    if not isinstance(values, dict) or not values:
        raise ValueError("feed_mass_fractions must map each feed polymer to its mass fraction or percent")
    resolved: dict[str, float] = {}
    for polymer, value in values.items():
        name = (
            _resolve_polymer(polymer, "feed_mass_fractions") if resolve_polymers
            else str(polymer or "").strip()
        )
        if not name:
            raise ValueError("every feed polymer must have a name")
        resolved[name] = resolved.get(name, 0.0) + _finite(value, f"feed fraction for {polymer}")
    total = sum(resolved.values())
    if total <= 0:
        raise ValueError("feed composition must have positive mass")
    if total > 1.000001:
        if abs(total - 100.0) > 0.01:
            raise ValueError("feed percentages must sum to 100")
        resolved = {key: value / 100.0 for key, value in resolved.items()}
    elif abs(total - 1.0) > 0.0001:
        raise ValueError("feed mass fractions must sum to 1")
    if any(value <= 0 for value in resolved.values()):
        raise ValueError("every feed mass fraction must be positive")
    return resolved


def _classify_live_feed_polymers(
    names: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split feed labels into unrecognised vs recognised-but-unmodelled.

    Recognition is thermo.resolve_polymer_identity. Unmodelled is absence
    from the live parameter surface after that lookup, not membership in a
    bad-name list. Generic PE expands to modelled LDPE/HDPE and is neither.
    """
    modelled = set(tea_polymer_parameters.live_identity_map())
    unrecognised: list[str] = []
    unmodelled: list[str] = []
    seen_unrecognised: set[str] = set()
    seen_unmodelled: set[str] = set()
    for name in names:
        token = str(name or "").strip()
        if not token:
            continue
        identity = thermo.resolve_polymer_identity(token)
        if identity is None:
            if token not in seen_unrecognised:
                seen_unrecognised.add(token)
                unrecognised.append(token)
            continue
        key = str(identity).upper()
        if key in modelled:
            continue
        if any(
            str(member).upper() in modelled
            for member in thermo.expand_polymer_identity(token)
        ):
            continue
        if key not in seen_unmodelled:
            seen_unmodelled.add(key)
            unmodelled.append(str(identity))
    return tuple(unrecognised), tuple(unmodelled)


def _join_polymer_names(names: Sequence[str]) -> str:
    items = [str(name) for name in names]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


@dataclass(frozen=True)
class _FeedRequest:
    """A feed to be costed that names no route yet. fractions is empty when only the materials were named."""

    polymers: list[str]
    fractions: dict[str, float]
    capacity: float | None
    capacity_basis: str
    energy_case: str | None
    metrics: list[str]


def _capacity_basis(processing_capacity: Any, product_capacity: Any) -> str:
    if product_capacity is not None:
        return "recovered_product"
    return "total_feed" if processing_capacity is not None else "unspecified"


def _positive_capacity(value: Any) -> float | None:
    capacity = None if value is None else _finite(value, "requested_capacity_mt_per_yr")
    if capacity is not None and capacity <= 0:
        raise ValueError("requested capacity must be positive")
    return capacity


def _requested_feed(
    feed_mass_fractions: Optional[dict[str, float]], feed_polymers: Optional[list[str]],
) -> tuple[list[str], dict[str, float]]:
    """The polymers of the feed and, when they were given, their mass fractions."""
    if feed_mass_fractions:
        feed: dict[str, float] = {}
        for name, fraction in _composition(feed_mass_fractions, resolve_polymers=False).items():
            # PE and polyethylene mean LDPE unless the user names HDPE, as expand_polymer_identity reads them below.
            label = "LDPE" if thermo.resolve_polymer_identity(name) == "PE" else name
            feed[label] = feed.get(label, 0.0) + fraction
        return list(feed), feed
    if not isinstance(feed_polymers, list) or not feed_polymers:
        raise ValueError("Supply feed_polymers or feed_mass_fractions for a new feed-level request")
    names: list[str] = []
    for item in feed_polymers:
        supplied = str(item).strip()
        if not supplied:
            continue
        members = thermo.expand_polymer_identity(supplied) or (thermo.resolve_polymer_identity(supplied) or supplied,)
        names.extend(name for name in members if name not in names)
    if not names:
        raise ValueError("feed_polymers must contain at least one material label")
    return names, {}


def _feed_scale_capacities(
    comparison_capacities: Any, capacity: float | None, feed: Mapping[str, float],
) -> list[float]:
    if not feed:
        raise ValueError("scale comparison requires feed mass fractions, not material labels alone")
    if not isinstance(comparison_capacities, list) or capacity is None:
        raise ValueError("scale comparison requires a baseline total-feed capacity and a list of comparison capacities")
    capacities = list(dict.fromkeys([
        capacity, *(_finite(value, "comparison_capacities_mt_per_yr") for value in comparison_capacities),
    ]))
    if not 2 <= len(capacities) <= 6 or any(value <= 0 for value in capacities):
        raise ValueError("scale comparison requires two to six distinct positive capacities")
    return capacities


def _feed_basis_gap(
    feed_mass_fractions: Optional[dict[str, float]],
    feed_polymers: Optional[list[str]],
    *,
    processing_capacity: Any,
    product_capacity: Any,
    comparison_capacities: Any,
    energy_case: Optional[str],
    metrics: list[str],
) -> _ScenarioInputError:
    """What is missing before a feed that is not the stored route's can be costed; no route is chosen for it."""
    try:
        names, fractions = _requested_feed(feed_mass_fractions, feed_polymers)
        capacity = _positive_capacity(processing_capacity if product_capacity is None else product_capacity)
        scale_capacities = (
            None if comparison_capacities is None
            else _feed_scale_capacities(comparison_capacities, capacity, fractions)
        )
    except ValueError as error:
        return _ScenarioInputError(str(error), error_code="invalid_route_basis")
    feed = _FeedRequest(
        polymers=names,
        fractions=fractions,
        capacity=capacity,
        capacity_basis=_capacity_basis(processing_capacity, product_capacity),
        energy_case=_energy_case_token(energy_case) if energy_case else None,
        metrics=metrics,
    )
    unrecognised, unmodelled = _classify_live_feed_polymers(names)
    if unrecognised or unmodelled:
        return _unsupported_feed(feed, unrecognised, unmodelled)
    if scale_capacities:
        return _feed_scale_gap(feed, scale_capacities)
    return _feed_route_gap(feed)


def _unsupported_feed(
    feed: _FeedRequest, unrecognised: Sequence[str], unsupported: Sequence[str],
) -> _ScenarioInputError:
    """Refuse a feed whose labels are unrecognised or have no live process model.

    Unrecognised names must not be worded as missing a process model.
    Recognised-but-unmodelled names keep the modelled-set refusal.
    """
    targets = tea_polymer_parameters.live_grid_targets()
    sentences: list[str] = []
    process_data_gaps: list[str] = []
    missing_codes: list[str] = []
    warnings = ["No MSP, TCI, AOC, or GWP value was calculated."]
    if unrecognised:
        named = _join_polymer_names(unrecognised)
        copula = "is" if len(unrecognised) == 1 else "are"
        noun = "identity" if len(unrecognised) == 1 else "identities"
        sentences.append(f"{named} {copula} not a recognised polymer {noun}.")
        process_data_gaps.append(f"No TEA/LCA process-model claim applies to {named}.")
        missing_codes.append("recognised_polymer_identity")
        warnings.append("Do not treat an unrecognised name as a polymer this system cannot cost.")
    if unsupported:
        named = _join_polymer_names(unsupported)
        verb = "has" if len(unsupported) == 1 else "have"
        sentences.append(
            f"{named} {verb} no live TEA process model, so completing a "
            "separation route and plant basis cannot produce TEA/LCA for this "
            f"feed. Live process models exist only for {_join_polymer_names(targets)}; LDPE and "
            "HDPE share the PE process."
        )
        process_data_gaps.append(f"No additional process inputs can create a TEA/LCA model for {named}.")
        missing_codes.append("live_process_model")
        warnings.append("Do not collect a route or plant basis as if that would enable this TEA.")
    return _ScenarioInputError(
        " ".join(sentences),
        error_code="uncostable_initial_feed_basis",
        analysis_type="tea_unrecognised_feed_polymer" if unrecognised else "tea_unsupported_live_target",
        can_estimate_msp=False,
        can_estimate_gwp=False,
        estimate_quality="not_calculated",
        exact_cache_basis_available=False,
        route_source="requested_feed_without_route",
        requested_feed_polymers=feed.polymers,
        requested_feed_mass_fractions=feed.fractions,
        requested_capacity_mt_per_yr=feed.capacity,
        requested_capacity_basis=feed.capacity_basis,
        requested_metrics=feed.metrics,
        energy_case=feed.energy_case,
        cached_target_polymers=_cached_target_polymers(),
        unrecognised_feed_polymers=list(unrecognised),
        unsupported_live_targets=list(unsupported),
        supported_live_targets=list(targets),
        missing_basis_codes=missing_codes,
        missing_process_inputs=[],
        process_data_gaps=process_data_gaps,
        warnings=warnings,
    )


def _missing_feed_inputs(feed: _FeedRequest) -> tuple[list[str], list[str]]:
    """What a feed-level request still has to supply: the codes, and the sentences to ask for it."""
    missing = [
        ("complete_separation_route",
         "Define a complete separation route and identify which feed polymer is dissolved at each stage."),
        ("solvent_selection",
         "Select the solvent and exact dissolution and collection setpoints for each stage."),
        ("dissolution_collection_setpoints", ""),
        ("recovery_product_basis",
         "Define recovery yields and the product basis needed to convert feed throughput into product economics."),
    ]
    if not feed.fractions:
        missing.insert(0, (
            "feed_composition", "Supply the mass fraction of every named feed polymer; no composition was inferred.",
        ))
    if feed.capacity is None:
        missing.append((
            "plant_capacity", "Supply the plant capacity and state whether it is total feed or recovered product.",
        ))
    if not feed.energy_case:
        missing.append(("energy_case", "Select the process energy case."))
    return [code for code, _text in missing], [text for _code, text in missing if text]


def _stage_cache_coverage(capacity: float, stored: Sequence[float]) -> str:
    if not stored:
        return "no_record"
    if capacity < stored[0]:
        return "below"
    return "above" if capacity > stored[-1] else "within"


def _feed_scale_gap(feed: _FeedRequest, scale_capacities: Sequence[float]) -> _ScenarioInputError:
    missing_codes, missing = _missing_feed_inputs(feed)
    stored_capacities = {
        polymer: sorted({
            float(record["config"]["processing_capacity"]) for record in _records()
            if _key(record["config"].get("target_plastic")) == _key(polymer)
            and (
                not feed.energy_case
                or str(record["config"].get("energy_case") or "").upper() == feed.energy_case
            )
        })
        for polymer in sorted(set(feed.polymers))
    }
    stage_capacities = {
        f"{total:g}": {polymer: total * fraction for polymer, fraction in feed.fractions.items()}
        for total in scale_capacities
    }
    coverage = {
        total: {
            polymer: _stage_cache_coverage(stages[polymer], stored)
            for polymer, stored in stored_capacities.items()
        }
        for total, stages in stage_capacities.items()
    }
    return _ScenarioInputError(
        "The requested scales can be checked against stage-cache coverage, but no integrated economies-of-scale or "
        "emissions-intensity result can be calculated without a complete route.",
        error_code="uncostable_feed_scale_basis",
        analysis_type="tea_feed_scale_basis_gap",
        can_estimate_msp=False,
        can_estimate_gwp=False,
        can_compare_scale=False,
        economies_of_scale_calculated=False,
        emissions_intensity_change_calculated=False,
        estimate_quality="not_calculated",
        exact_cache_basis_available=False,
        route_source="requested_feed_without_route",
        requested_feed_polymers=feed.polymers,
        requested_feed_mass_fractions=feed.fractions,
        requested_capacity_mt_per_yr=feed.capacity,
        requested_capacity_basis="total_feed",
        requested_scale_capacities_mt_per_yr=scale_capacities,
        conditional_stage_capacities_mt_per_yr=stage_capacities,
        cache_capacity_ranges_mt_per_yr=stored_capacities,
        conditional_cache_coverage=coverage,
        requested_metrics=feed.metrics,
        energy_case=feed.energy_case,
        energy_case_description=_ENERGY_CASES.get(feed.energy_case),
        available_cache_energy_cases=list(_ENERGY_CASES),
        energy_case_descriptions=dict(_ENERGY_CASES),
        can_compare_energy_cases=False,
        missing_basis_codes=[*missing_codes, "integrated_scale_process_evidence"],
        missing_process_inputs=missing,
        scale_comparison_basis="conditional stage-cache coverage only",
        process_data_gaps=[
            "The stage capacities are feed-fraction arithmetic, not recovered-product throughput or an integrated process mass balance.",
            "Being inside a cached stage-capacity range does not establish an exact record for the requested grade, route, solvent, setpoints, recovery, or product basis.",
            "No MSP, GWP intensity, or total annual emissions value was calculated at either scale.",
        ],
        warnings=[
            "Do not infer economies of scale or an emissions-intensity trend from cache-range coverage.",
            "PE and polyethylene are read as LDPE (owner rule); HDPE is used only when named.",
        ],
    )


def _feed_route_gap(feed: _FeedRequest) -> _ScenarioInputError:
    missing_codes, missing = _missing_feed_inputs(feed)
    lca_fields = {
        str(key).casefold() for record in _records() for key in (record.get("result", {}).get("lca") or {})
    }
    scopes_available = all(
        any(re.search(rf"scope[_ -]?{number}\b", key) for key in lca_fields) for number in (1, 2)
    )
    return _ScenarioInputError(
        "No defensible MSP, capital cost, or operating cost can be calculated from this feed request alone.",
        error_code="uncostable_initial_feed_basis",
        analysis_type="tea_feed_basis_gap",
        can_estimate_msp=False,
        estimate_quality="not_calculated",
        exact_cache_basis_available=False,
        route_source="requested_feed_without_route",
        requested_feed_polymers=feed.polymers,
        requested_feed_mass_fractions=feed.fractions,
        requested_capacity_mt_per_yr=feed.capacity,
        requested_capacity_basis=feed.capacity_basis,
        requested_metrics=feed.metrics,
        energy_case=feed.energy_case,
        cached_target_polymers=_cached_target_polymers(),
        available_cache_energy_cases=list(_ENERGY_CASES),
        energy_case_descriptions=dict(_ENERGY_CASES),
        cache_energy_case_coverage={case: _cached_target_polymers(case) for case in _ENERGY_CASES},
        can_compare_energy_cases=False,
        cache_total_gwp_available="gwp_kg_co2e_per_kg" in lca_fields,
        scope_1_2_attribution_available=scopes_available,
        scope_attribution_data_gap=(
            None if scopes_available else
            "The admitted cache has no sourced fields separating direct/on-site fuel emissions from purchased electricity."
        ),
        missing_basis_codes=missing_codes,
        missing_process_inputs=missing,
        process_data_gaps=[
            "The admitted cache contains stage records for selected polymers, solvents, capacities, and energy cases; it contains no exact integrated record for this requested feed and capacity.",
            "Any estimate based on a different polymer grade, route, composition, or scale would be a screening analog rather than an exact process result.",
        ],
        warnings=[
            "No MSP, TCI, AOC, or GWP value was calculated.",
            "PE and polyethylene are read as LDPE (owner rule); HDPE is used only when named.",
        ],
    )


def _route_products(route: Mapping[str, Any]) -> list[str]:
    """The polymers a route separates: one per dissolution step, then what is left undissolved."""
    dissolved = [
        str(step["dissolved_polymer"]) for step in route.get("steps") or [] if step.get("dissolved_polymer")
    ]
    return dissolved + ([str(route["final_residue"])] if route.get("final_residue") else [])


def _names_the_route_polymers(feed_polymers: list[str], route: Mapping[str, Any]) -> bool:
    try:
        supplied = set(_expand_polymers(feed_polymers, "feed polymer"))
        of_route = {_resolve_polymer(name) for name in _route_products(route)}
    except ValueError:
        return False
    return bool(of_route) and supplied == of_route


def _product_portfolio_gap(
    route: Mapping[str, Any],
    product_count: Any,
    selection_basis: str,
    *,
    processing_capacity: Any,
    product_capacity: Any,
    metrics: list[str],
) -> _ScenarioInputError:
    """Choosing products by their value: the typed answer is what a value ranking would need, never a choice."""
    products = _route_products(route)
    if (
        isinstance(product_count, bool)
        or not isinstance(product_count, int)
        or not 1 <= product_count <= len(products)
        or selection_basis != "highest_value"
    ):
        return _ScenarioInputError(
            "Product selection requires a valid requested_product_count and product_selection_basis='highest_value'.",
            error_code="invalid_product_selection_basis",
        )
    try:
        capacity = _positive_capacity(processing_capacity if product_capacity is None else product_capacity)
    except ValueError as error:
        return _ScenarioInputError(str(error), error_code="invalid_route_basis")
    return _ScenarioInputError(
        "No defensible product-value ranking, MSP, or GWP estimate can be calculated from the stored thermodynamic route.",
        error_code="uncostable_product_portfolio",
        analysis_type="tea_route_portfolio_basis_gap",
        can_estimate_msp=False,
        can_estimate_gwp=False,
        can_rank_product_value=False,
        route_source="typed_session_state",
        route_products=products,
        requested_product_count=product_count,
        product_selection_basis=selection_basis,
        requested_metrics=metrics,
        requested_capacity_mt_per_yr=capacity,
        requested_capacity_basis=_capacity_basis(processing_capacity, product_capacity),
        feed_composition_available=False,
        target_products=[],
        value_ranking_available=False,
        exact_route_process_basis_available=False,
        missing_basis_codes=[
            "target_product_identity", "product_value_basis",
            "feed_composition", "product_recovery_yields",
            "product_capacity_allocation", "collection_product_basis",
            "solvent_recycle_loss", "energy_case",
            "route_product_process_evidence",
        ],
        missing_process_inputs=[
            "Name the requested product polymers and define the comparable product-value or market-price basis; the thermodynamic route does not rank products by value.",
            "Supply the full feed composition and per-polymer recovery yields needed to convert feed into recovered products.",
            "State whether the requested recovered-product capacity is combined across products or applies to each product, then allocate that capacity.",
            "Define route-stage collection, product specifications, solvent loading/recycle/loss, and the process energy case.",
            "Generate route- and product-specific process evidence on one MSP and cradle-to-gate GWP basis.",
        ],
        process_data_gaps=[
            "The stored route is a thermodynamic sequence, not an integrated process or product-value ranking.",
            "No common product-specific MSP or cradle-to-gate GWP basis was evaluated.",
        ],
        warnings=[
            "No polymers were selected as highest value.",
            "No MSP, TCI, AOC, GWP, recovery, or landfill allocation was calculated.",
        ],
    )


def _product_capacity_gap(
    route: Mapping[str, Any], product_capacity: Any, product_quality_intent: Any,
) -> _ScenarioInputError:
    try:
        capacity = _finite(product_capacity, "product_capacity_mt_per_yr")
        if capacity <= 0:
            raise ValueError("product_capacity_mt_per_yr must be positive")
    except ValueError as error:
        return _ScenarioInputError(str(error), error_code="invalid_route_basis")
    return _ScenarioInputError(
        "Recovered-product capacity cannot be converted to route feed throughput without a validated recovery basis.",
        error_code="product_capacity_requires_recovery_basis",
        analysis_type="tea_route_basis_gap",
        can_estimate_msp=False,
        route_source="typed_session_state",
        requested_capacity_mt_per_yr=capacity,
        requested_capacity_basis="recovered_product",
        product_quality_intent=str(product_quality_intent or "").strip() or None,
        product_quality_validation="not_modeled",
        steps=list(route.get("steps") or []),
        final_residue=route.get("final_residue"),
        missing_process_inputs=["Supply a validated recovery yield or state total-feed throughput instead."],
        warnings=["No MSP, TCI, AOC, or GWP value was calculated."],
    )


@dataclass(frozen=True)
class _RoutePlant:
    """What every stage of a costed route shares. defaulted holds the fields the caller left out, with the value used."""

    route: dict[str, Any]
    composition: dict[str, float]
    capacity: float
    energy_case: str
    precipitation_c: float
    metrics: list[str]
    defaulted: dict[str, Any]

    @property
    def residue_fraction(self) -> float:
        dissolved = {str(step["dissolved_polymer"]) for step in self.route.get("steps") or []}
        return sum(fraction for polymer, fraction in self.composition.items() if polymer not in dissolved)


def _route_plant(
    route: dict[str, Any], feed_mass_fractions: Any, fields: Mapping[str, Any], defaulted: dict[str, Any],
    metrics: list[str],
) -> _RoutePlant:
    if not feed_mass_fractions:
        raise _ScenarioInputError(
            "No stored feed composition is available for this route.",
            error_code="missing_feed_composition", consumed_route=route,
        )
    try:
        composition = _composition(feed_mass_fractions)
        capacity = _finite(fields["processing_capacity_mt_per_yr"], "processing_capacity_mt_per_yr")
        precipitation = _finite(fields["precipitation_temperature_c"], "precipitation_temperature_c")
        if capacity <= 0:
            raise ValueError("processing_capacity_mt_per_yr must be positive")
    except _InputError:
        raise
    except ValueError as error:
        raise _ScenarioInputError(str(error), error_code="invalid_route_basis") from None
    expected = set(_route_products(route))
    if set(composition) != expected:
        raise _ScenarioInputError(
            "Feed composition must cover exactly the polymers in the stored route.",
            error_code="route_feed_mismatch", route_polymers=sorted(expected),
            supplied_polymers=sorted(composition), consumed_route=route,
        )
    return _RoutePlant(
        route=route,
        composition=composition,
        capacity=capacity,
        energy_case=_energy_case_token(fields["energy_case"]),
        precipitation_c=precipitation,
        metrics=metrics,
        defaulted=defaulted,
    )


@dataclass(frozen=True)
class _RouteStage:
    """One dissolution step on the feed that reaches it. The fractions are of the route's feed."""

    index: int
    step: dict[str, Any]
    polymer: str
    feed_fraction: float
    entering_fraction: float
    capacity: float
    config: dict[str, Any] | None  # None when the solvent has no admitted price; unpriced then says so
    unpriced: str = ""

    @property
    def target_mass_percent(self) -> float:
        return round(100.0 * self.feed_fraction / self.entering_fraction, 10)


def _route_stages(plant: _RoutePlant) -> list[_RouteStage]:
    """The stages to run, in order. A stage whose solvent has no price ends the list: nothing after it can be costed."""
    stages: list[_RouteStage] = []
    remaining = dict(plant.composition)
    for index, step in enumerate(plant.route.get("steps") or [], 1):
        if _tea_route_step_kind(step) == "wash":
            raise _wash_not_derived(index, step, plant.route)
        polymer = str(step["dissolved_polymer"])
        entering_fraction = sum(remaining.values())
        stage = _RouteStage(
            index=index,
            step=step,
            polymer=polymer,
            feed_fraction=remaining.pop(polymer),
            entering_fraction=entering_fraction,
            capacity=round(plant.capacity * entering_fraction, 10),
            config=None,
        )
        try:
            config = _scenario_config({
                "solvent": step["solvent"],
                "target_polymer": polymer,
                "target_mass_percent": stage.target_mass_percent,
                "processing_capacity_mt_per_yr": stage.capacity,
                "energy_case": plant.energy_case,
                "dissolution_temp_c": step["temperature_c"],
                "precipitation_temp_c": plant.precipitation_c,
                **_stored_route_named_remainder(str(step["solvent"])),
            })
        except _MissingScenarioBasis as error:
            stages.append(replace(stage, unpriced=str(error)))
            break
        except _ScenarioInputError as error:
            raise _ScenarioInputError(
                str(error), error_code=error.error_code, stage=index, **error.details,
            ) from None
        except ValueError as error:
            raise _ScenarioInputError(str(error), error_code="invalid_route_stage", stage=index) from None
        stages.append(replace(stage, config=config))
    return stages


def _unpriced_stage_result(stage: _RouteStage, plant: _RoutePlant) -> dict[str, Any]:
    return {
        "success": False,
        "error_type": "insufficient_surrogate_evidence",
        "error": stage.unpriced,
        "config": {
            "target_plastic": stage.polymer,
            "solvent": thermo.canonical_solvent_name(str(stage.step["solvent"])),
            "energy_case": plant.energy_case,
            "target_plastic_percent": stage.target_mass_percent,
            "processing_capacity": stage.capacity,
            "dissolution_temperature_c": stage.step["temperature_c"],
            "precipitation_temperature_c": plant.precipitation_c,
        },
    }


def _failed_route_fields(plant: _RoutePlant, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What a refusal says of the route it could not cost; the last row is the failed stage."""
    return {
        "route_source": "typed_session_state",
        "route_signature": route_evidence_signature(plant.route),
        "consumed_route": plant.route,
        "feed_mass_fractions": plant.composition,
        "processing_capacity_mt_per_yr": plant.capacity,
        "requested_capacity_basis": "total_feed",
        "energy_case": plant.energy_case,
        "requested_metrics": plant.metrics,
        "failed_stage": rows[-1],
        "completed_stage_results": list(rows[:-1]),
    }


def _design_point_unavailable(
    stage: _RouteStage, plant: _RoutePlant, rows: Sequence[dict[str, Any]], design_point: Mapping[str, Any],
) -> _ScenarioInputError:
    requested = design_point["requested_stage_basis"]
    reference = design_point["example_reference_design_point"]
    return _ScenarioInputError(
        f"No admitted process record matches route stage {stage.index} at the feed-derived design point "
        f"({requested['target_mass_percent']:g} wt%, {requested['processing_capacity_mt_per_yr']:g} MT/yr). "
        f"A disclosed reference uses {reference['target_mass_percent']:g} wt% at "
        f"{reference['processing_capacity_mt_per_yr']:g} MT/yr under {reference['energy_case']}, "
        f"{reference['dissolution_temperature_c']:g} C dissolution, and "
        f"{reference['precipitation_temperature_c']:g} C precipitation. It is a different design point for a "
        "potentially different plant and was not used to cost or rank the route.",
        error_code="route_stage_design_point_unavailable",
        analysis_type="tea_route_design_point_gap",
        can_estimate_msp=False,
        can_estimate_gwp=False,
        can_cost_route=False,
        can_rank_route=False,
        reference_evidence_role=_REFERENCE_DESIGN_POINT_ROLE,
        requested_stage_basis={"stage": stage.index, **requested},
        available_reference_design_points=design_point["available_reference_design_points"],
        basis_differences=design_point["basis_differences"],
        **_failed_route_fields(plant, rows),
        missing_basis_codes=["exact_route_stage_design_point", "route_stage_process_evidence"],
        missing_process_inputs=[
            "Generate an admitted process record matching requested_stage_basis, or explicitly restate the "
            "feed and capacity to an available reference design point.",
            "Define stage solvent loading, collection and recovery, recycle loss, and product specification "
            "on that same design point.",
        ],
        process_data_gaps=[
            "A same-pair process record exists, but its process coordinates do not match the feed-derived route "
            "stage.",
            "Reference design points describe their own plant basis and cannot be substituted into this route "
            "cost or ranking.",
        ],
        warnings=[
            "No MSP, TCI, AOC, GWP, or energy value was calculated for the full route.",
            "Restating the question to an available reference design point changes the plant basis being asked "
            "about.",
            "Completed earlier stage rows, if any, do not establish integrated-route economics.",
        ],
    )


def _uncostable_stage(
    stage: _RouteStage, plant: _RoutePlant, rows: Sequence[dict[str, Any]],
) -> _ScenarioInputError:
    polymer = stage.polymer
    return _ScenarioInputError(
        f"No defensible process basis is available for route stage {stage.index} ({polymer}).",
        error_code="uncostable_route_stage",
        analysis_type="tea_route_basis_gap",
        can_estimate_msp=False,
        can_estimate_gwp=False,
        **_failed_route_fields(plant, rows),
        missing_basis_codes=["route_stage_process_evidence", "exact_or_admitted_analog_process_basis"],
        missing_process_inputs=[
            f"Generate an admitted process record or validated analog basis for {polymer} in {stage.step['solvent']} at {stage.step['temperature_c']:g} C.",
            "Define stage solvent loading, collection and recovery, recycle loss, and product specification on the same route basis.",
        ],
        process_data_gaps=[
            "The thermodynamic route is complete, but a complete separation route is not itself a TEA/LCA process basis.",
            f"The admitted cache has no process analog for {polymer}; records for other polymers are not substituted.",
        ],
        warnings=[
            "No MSP, TCI, AOC, GWP, or energy value was calculated for the full route.",
            "Completed earlier stage rows, if any, do not establish integrated-route economics.",
        ],
    )


def _stage_failure(stage: _RouteStage, plant: _RoutePlant, rows: Sequence[dict[str, Any]]) -> _ScenarioInputError:
    """Why the stage of the last row has no result, and with it the route."""
    if rows[-1].get("error_type") not in {
        "python_version", "surrogate_unavailable", "insufficient_surrogate_evidence",
    }:
        return _ScenarioInputError(
            f"TEA stage {stage.index} ({stage.polymer}) could not be evaluated.",
            error_code="route_stage_failed", failed_stage=rows[-1],
            completed_stage_results=list(rows[:-1]), route_source="typed_session_state",
            consumed_route=plant.route, live_engine=live_engine_status(),
        )
    design_point = None if stage.config is None else _reference_design_point_contract(stage.config)
    if design_point is None:
        return _uncostable_stage(stage, plant, rows)
    return _design_point_unavailable(stage, plant, rows, design_point)


def _estimate_evidence(rows: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    """What the stages that were estimated rather than simulated rest on."""
    estimated = [(row, row.get("estimate_basis") or {}) for row in rows]
    return {
        "analog_solvents": sorted({
            str(basis["analog_solvent"]) for _row, basis in estimated if basis.get("analog_solvent")
        }),
        "extrapolated": [row["label"] for row, basis in estimated if basis.get("capacity_extrapolated")],
        "no_temperature_adjustment": [
            row["label"] for row, basis in estimated
            if basis and not basis.get("temperature_adjustment_available")
        ],
    }


def _estimate_limitations(
    analog_solvents: Sequence[str], extrapolated: Sequence[str], no_temperature_adjustment: Sequence[str],
) -> dict[str, Any]:
    return {
        "selected_route_solvents_directly_simulated": False,
        "analog_solvents": analog_solvents,
        "capacity_extrapolated_stages": extrapolated,
        "uncertainty_interval_available": False,
        "solvent_substitution_reflected_in_gwp": False,
        "missing_temperature_adjustment_stages": no_temperature_adjustment,
    }


def _estimate_data_gaps(evidence: Mapping[str, Sequence[str]]) -> list[str]:
    gaps = [
        "Stage economics are cache-derived analog estimates, not simulations of the selected solvents or an integrated plant.",
        "The screening estimator does not provide uncertainty or confidence intervals.",
        "Solvent prices are adjusted from the V12-0 TEA assumptions table; solvent substitution is not reflected in estimated GWP.",
    ]
    if evidence["extrapolated"]:
        gaps.append(
            "Requested capacities are outside the cached scale range for: " + ", ".join(evidence["extrapolated"]) + "."
        )
    if evidence["no_temperature_adjustment"]:
        gaps.append(
            "No cached temperature sensitivity was available for: "
            + ", ".join(evidence["no_temperature_adjustment"]) + "."
        )
    return gaps


def _route_cache_status(modes: set[str]) -> str:
    if modes == {"cache"}:
        return "exact"
    if modes == {"screening_estimate"}:
        return "surrogate"
    return "mixed_exact_and_surrogate" if "screening_estimate" in modes else "mixed_or_live"


def _costed_route(
    plant: _RoutePlant, rows: list[dict[str, Any]], results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """The answer for a route whose every stage has a result."""
    total_gwp = sum(float(row["modeled_stage_gwp_t_co2e_per_yr"]) for row in rows)
    for row in rows:
        row["modeled_stage_gwp_contribution_fraction"] = (
            float(row["modeled_stage_gwp_t_co2e_per_yr"]) / total_gwp if total_gwp > 0 else 0.0
        )
    dissolved_fraction = sum(float(row["original_feed_mass_fraction"]) for row in rows)

    def weighted(field: str) -> float:
        return sum(
            float(row[field]) * float(row["original_feed_mass_fraction"])
            for row in rows
        ) / dissolved_fraction

    modes = [str(row["engine_mode"]) for row in rows]
    uses_estimate = "screening_estimate" in modes
    evidence = _estimate_evidence(rows)
    dominant_gwp = max(rows, key=lambda row: float(row["modeled_stage_gwp_t_co2e_per_yr"]))
    return {
        "analysis_type": "multistage_route_tea_lca",
        "engine_mode": modes[0] if len(set(modes)) == 1 else "mixed",
        "cache_match_status": _route_cache_status(set(modes)),
        "route_source": "typed_session_state",
        "feed_composition_source": "tool_argument",
        "requested_metrics": plant.metrics,
        "route_signature": route_evidence_signature(plant.route),
        "consumed_route": plant.route,
        "feed_mass_fractions": plant.composition,
        "processing_capacity_mt_per_yr": plant.capacity,
        "energy_case": plant.energy_case,
        "energy_case_description": _ENERGY_CASES.get(plant.energy_case),
        "precipitation_temperature_c": plant.precipitation_c,
        "field_origin": {
            name: "default" if name in plant.defaulted else "supplied"
            for name in ("processing_capacity_mt_per_yr", "energy_case", "precipitation_temperature_c")
        },
        **({"silently_defaulted": plant.defaulted} if plant.defaulted else {}),
        "stage_results": rows,
        "dissolution_stage_feed_fraction": dissolved_fraction,
        "final_residue": plant.route.get("final_residue"),
        "designated_residue_feed_fraction": plant.residue_fraction,
        "total_stage_tci_usd": sum(float(row["tci_usd"]) for row in rows),
        "total_stage_aoc_usd_per_yr": sum(float(row["aoc_usd_per_yr"]) for row in rows),
        "mass_weighted_recovered_msp_usd_per_kg": weighted("msp_usd_per_kg"),
        "mass_weighted_recovered_gwp_kg_co2e_per_kg": weighted("gwp_kg_co2e_per_kg"),
        "modeled_dissolution_stage_gwp_t_co2e_per_yr": total_gwp,
        "dominant_gwp_stage": {
            key: dominant_gwp[key] for key in (
                "stage", "polymer", "solvent",
                "modeled_stage_product_mt_per_yr",
                "gwp_kg_co2e_per_kg",
                "modeled_stage_gwp_t_co2e_per_yr",
                "modeled_stage_gwp_contribution_fraction",
            )
        },
        "gwp_contribution_basis": (
            "stage product mass from typed feed composition multiplied by stage GWP intensity; "
            "excludes designated-residue impacts and does not establish recovery"
        ),
        "gwp_system_boundary": (
            "cached process-model cradle-to-gate screen per modeled dissolution-stage product; "
            "not a full product life cycle"
        ),
        "metric_units": _comparison_metric_units(rows),
        "provenance": _provenance(modes),
        "process_details": [
            detail for row, result in zip(rows, results)
            if (detail := _process_details(str(row["label"]), result)) is not None
        ],
        "process_data_gaps": [
            *(
                ["Cached corpus does not contain unit-level equipment sizes or full stream mass balances."]
                if set(modes) == {"cache"} or uses_estimate else []
            ),
            *(_estimate_data_gaps(evidence) if uses_estimate else []),
            *_lca_coverage_gaps(results),
        ],
        "estimate_quality": "screening_only" if uses_estimate else "exact_simulation_evidence",
        "estimate_limitations": _estimate_limitations(**evidence) if uses_estimate else {},
        "warnings": [
            "The stored thermodynamic route supplies solvents and setpoints; it does not establish stage recovery or purity.",
            "Summed TCI/AOC assume separate stage simulations and are not an integrated-facility design or cash flow.",
            "Mass-weighted MSP/GWP cover modeled dissolved-stage products only; the final residue is not economically credited.",
            (
                "Screening estimates fit cache-derived capacity exponents and apply source-table solvent-price and available temperature adjustments."
                if uses_estimate else
                "Cached results are exact prior subprocess simulations, never interpolated process economics."
            ),
            "Cached energy intensities correct the legacy worker's annual-total/hourly-flow normalization error using 8,409.6 operating hours per year.",
        ],
    }


def _route_scale_capacities(comparison_capacities: Any, feed_capacity: Any) -> list[float]:
    if not isinstance(comparison_capacities, list):
        raise _ScenarioInputError(
            "comparison_capacities_mt_per_yr must be a list", error_code="invalid_scale_comparison",
        )
    try:
        capacities = list(dict.fromkeys([
            _finite(feed_capacity, "processing_capacity_mt_per_yr"),
            *(_finite(value, "comparison_capacities_mt_per_yr") for value in comparison_capacities),
        ]))
    except ValueError as error:
        raise _ScenarioInputError(str(error), error_code="invalid_scale_comparison") from None
    if not 2 <= len(capacities) <= 6 or any(value <= 0 for value in capacities):
        raise _ScenarioInputError(
            "Scale comparison requires two to six distinct positive capacities.",
            error_code="invalid_scale_comparison",
        )
    return capacities


def _scale_rows(capacities: Sequence[float], answers: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The route at each capacity, with its change from the first."""
    def measured(answer: Mapping[str, Any]) -> tuple[float, float, float]:
        return (
            float(answer["mass_weighted_recovered_msp_usd_per_kg"]),
            float(answer["mass_weighted_recovered_gwp_kg_co2e_per_kg"]),
            float(answer["modeled_dissolution_stage_gwp_t_co2e_per_yr"]),
        )

    baseline_msp, baseline_gwp, baseline_annual_gwp = measured(answers[0])
    if min(baseline_msp, baseline_gwp, baseline_annual_gwp) <= 0:
        raise _ScenarioInputError(
            "Scale-comparison baseline metrics must be positive.", error_code="invalid_scale_baseline",
        )
    rows = []
    for capacity, answer in zip(capacities, answers):
        msp, gwp, annual_gwp = measured(answer)
        rows.append({
            "label": f"{capacity:g}-mt-per-yr",
            "processing_capacity_mt_per_yr": capacity,
            "engine_mode": answer["engine_mode"],
            "cache_match_status": answer["cache_match_status"],
            "estimate_quality": answer["estimate_quality"],
            "provenance_class": {
                "cache": "exact_cached_simulation",
                "screening_estimate": "cache_derived_screening_estimate",
            }.get(answer["engine_mode"], "mixed_exact_and_screening"),
            "capacity_factor_from_baseline": capacity / capacities[0],
            "msp_usd_per_kg": msp,
            "msp_change_usd_per_kg_from_baseline": msp - baseline_msp,
            "msp_change_percent_from_baseline": 100.0 * (msp / baseline_msp - 1.0),
            "gwp_kg_co2e_per_kg": gwp,
            "gwp_t_co2e_per_mt": gwp,
            "gwp_change_t_co2e_per_mt_from_baseline": gwp - baseline_gwp,
            "gwp_change_percent_from_baseline": 100.0 * (gwp / baseline_gwp - 1.0),
            "modeled_dissolution_stage_gwp_t_co2e_per_yr": annual_gwp,
            "annual_gwp_factor_from_baseline": annual_gwp / baseline_annual_gwp,
        })
    return rows


def _compared_route_scales(
    capacities: Sequence[float], answers: Sequence[dict[str, Any]], metrics: list[str],
) -> dict[str, Any]:
    """The answer for one route costed at several capacities; the last capacity is the selected one."""
    scale_rows = _scale_rows(capacities, answers)
    selected = answers[-1]
    evidence = [_estimate_evidence(answer["stage_results"]) for answer in answers]
    modes = [str(answer["engine_mode"]) for answer in answers]
    estimate = any(answer["estimate_quality"] == "screening_only" for answer in answers)
    return {
        "analysis_type": "multistage_route_scale_comparison",
        "engine_mode": modes[0] if len(set(modes)) == 1 else "mixed",
        "cache_match_status": _route_cache_status(set(modes)),
        "route_source": "typed_session_state",
        "feed_composition_source": selected["feed_composition_source"],
        "requested_metrics": metrics,
        "route_signature": selected["route_signature"],
        "consumed_route": selected["consumed_route"],
        "feed_mass_fractions": selected["feed_mass_fractions"],
        "processing_capacity_mt_per_yr": capacities[-1],
        "scale_baseline_capacity_mt_per_yr": capacities[0],
        "scale_selected_capacity_mt_per_yr": capacities[-1],
        "energy_case": selected["energy_case"],
        "energy_case_description": selected["energy_case_description"],
        "stage_results": selected["stage_results"],
        "scale_comparison_rows": scale_rows,
        "scale_comparison_basis": (
            "same stored route, typed feed composition, energy case, dissolution setpoints, "
            "and precipitation setpoint at every capacity"
        ),
        "final_residue": selected["final_residue"],
        "designated_residue_feed_fraction": selected["designated_residue_feed_fraction"],
        "gwp_system_boundary": selected["gwp_system_boundary"],
        "metric_units": {
            **selected["metric_units"],
            "gwp_t_co2e_per_mt": "t CO2e/metric ton modeled dissolution-stage product",
        },
        "provenance": selected["provenance"],
        "process_data_gaps": list(dict.fromkeys(
            str(gap) for answer in answers for gap in answer["process_data_gaps"]
        )),
        "estimate_quality": "screening_only" if estimate else "exact_simulation_evidence",
        "estimate_limitations": _estimate_limitations(
            sorted({solvent for item in evidence for solvent in item["analog_solvents"]}),
            [
                f"{capacity:g}:{label}"
                for capacity, item in zip(capacities, evidence) for label in item["extrapolated"]
            ],
            sorted({label for item in evidence for label in item["no_temperature_adjustment"]}),
        ) if estimate else {},
        "warnings": [
            "Scale changes use cache-derived capacity exponents and analog-solvent evidence; they are not measured scale-up data.",
            "kg CO2e/kg product is numerically equal to t CO2e/metric ton product; total annual emissions can rise while this intensity falls.",
            "The stored route does not establish recovery or an integrated-facility design, and designated-residue impacts are excluded.",
        ],
    }


def _requested_route_metrics(requested_metrics: Optional[list[str]]) -> list[str]:
    metrics = list(dict.fromkeys(
        _REQUESTED_METRIC_ALIASES.get(token, token)
        for metric in requested_metrics or []
        if (token := str(metric).strip().casefold())
    ))
    if requested_metrics is not None and (
        not metrics or any(metric not in {"msp", "tci", "aoc", "gwp", "energy"} for metric in metrics)
    ):
        raise _ScenarioInputError(
            "requested_metrics must contain one or more of: msp, tci, aoc, gwp, energy.",
            error_code="invalid_requested_metrics",
        )
    return metrics
