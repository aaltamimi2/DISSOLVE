# Index of campaigns/plastchem-hpc

What is in `campaigns/plastchem-hpc`, in what order it was made, and what still counts. The folder is a finished
record; read [README.md](README.md) before changing anything in it.

This page lies beside the folder and not in it on purpose. `scripts/mirror_campaign_to_dissolve.py` overwrites files
inside the folder with those of another repository, and `scripts/publish_publication_sets.py` deletes what it does not
expect in `publication-sets/`. Neither writes here.

Paths below are relative to `campaigns/plastchem-hpc`. Script names are given without `.py`; `*` stands for any text.

## What was done

The campaign took the organic compounds of the PlastChem list, computed one COSMO surface for each with ORCA, and used
openCOSMO-RS to get how each compound divides between 32 solvents and 10 polymers, and whether it mixes with each
solvent. DISSOLVE serves the last release, `promotion-v14`: 8,903 compounds computed of 9,025 listed.

## What is where

| Folder or file | Content |
|---|---|
| `CHARTER.txt` | The rules of the campaign and every later decision, in order of date. A log, not a description of the end state. |
| `inputs/` | The lists of structures: the census of PlastChem, the first list (5,833 structures), the 500 to 700 g/mol list (270), the halogen list (1,250), the coverage list (1,887), the named compound sets, and the polymer conformers. |
| `scripts/` | 703 scripts, a copy of another repository (see the README). Families below. |
| `calculation-files/` | Receipts by phase: job plans, code pins, what ran and what failed. Also the code as it was sent to the cluster. |
| `reports/` | Reports as written at the time. Several are out of date, see below. |
| `opencosmo-outputs/` | Archive of every accepted COSMO surface, with its own README. Start there for the data. |
| `orca-calculation-files/` | Archive of the ORCA inputs and results, with its own README. |
| `publication-sets/` | The surfaces, runs and predictions of 38 compounds as plain files: 26 PFAS, 4 brominated flame retardants, 8 phthalates. |
| `a7-solvent-exclusion-plots/` | Plots of the polymer route comparison (A-7). |
| `CONTAMINANT_METHODS_WORKFLOW.md` | The method step by step, written in September. Out of date in places, see below. |
| `completed-contaminants-*.metadata.json` | Descriptions of early exports (16 and 17 September), replaced by the releases. |

## The pipeline, in order

| Step | What happens | Scripts that did it for the served release |
|---|---|---|
| 1. Choose | Filter PlastChem v1.0 by elements, size, charge and flexibility; write a list per tier | `build_halogen_inputs`, `plastchem_coverage`, `build_coverage_worklist` (the lists of A-3 and A-4 came ready-made, see `inputs/`) |
| 2. Prepare | Up to 300 RDKit conformers with a fixed seed, MMFF94 energies, keep the lowest | `prepare_campaign`, then `prepare_tier2`, `prepare_halogen`, `prepare_publication`, `prepare_coverage` |
| 3. ORCA | ORCA 6.1.1: BP86/def2-TZVP(-f) geometry, then the COSMO-RS surface | `pilot_runner`, `campaign_runner`, `tier2_runner`, `halogen_runner`, `publication_runner`, `coverage_runner` |
| 4. Accept | The optimised molecule must still have the bonds of the input (rule D-IDENT); since 13 October each hydrogen must also be on its own atom | `geometry_identity`, `identity_campaign`, `hydrogen_identity`, `template_identity` |
| 5. Polymers | ORCA surfaces for 284 conformers of 14 polymers; the 10 polymers with a complete set are used | `polymer_runner` |
| 6. Partition and miscibility | openCOSMO-RS 24a at 298.15 K for each compound, 32 solvents and 10 polymers, in two conventions; liquid-liquid equilibrium with each solvent at room and high temperature, with a verdict at 15 wt% | `phase9_worker` and `phase9_worker_cpu` (first 5,830), `supplement_partition_worker` and `supplement_lle_worker` (all later ones), staged by `newcontam_thermo` and `coverage_thermo` |
| 7. Release | Collect, check and seal `promotion-vN`; each release holds the one before unchanged unless a structure was withdrawn | `build_phase9_release` (v1), `build_promotion_v2`, `build_promotion_v3`, `build_promotion_coverage` (v4 on) |
| 8. Pack | Into the application's data files | `src/dissolve/plastchem_release.py`, not in this folder |
| 9. Temperature | The partition step again at 25 to 160 °C in steps of 5 °C | `temperature_*` |

## Releases

Compounds computed in each release. Only v14 is served.

| Release | Computed | Release | Computed | Release | Computed |
|---|---|---|---|---|---|
| v1 | 5,830 | v6 | 7,945 | v11 | 8,647 |
| v2 | 7,160 | v7 | 8,129 | v12 | 8,782 |
| v3 | 7,176 | v8 | 8,259 | v13 | 8,869 |
| v4 | 7,397 | v9 | 8,416 | **v14** | **8,903** |
| v5 | 7,792 | v10 | 8,547 | | |

By tier in v14: first campaign 5,803, CHNO of 500 to 700 g/mol 259, halogens 1,233, named sets 16, coverage 1,592.
Another 122 are listed but not computed: 113 failed and 9 carry an isotope label. The counts against the whole
PlastChem list are in `reports/plastchem-coverage-2026-10-24-v14/summary.json`: 9,464 of the 9,627 entries that can be
simulated (98.3%).

## Amendments

The charter was changed by numbered amendments. "Final" means the outcome is still in the served data or still holds.

| No., date (2026) | What | Script families | Evidence here | Status |
|---|---|---|---|---|
| A-1, 12 Sep | Test jobs on the cluster | first tests | none | Closed |
| A-2, 12 Sep | Pilot of 56 molecules | pilot | none (its report is not in this repository) | Final: 55 results were reused by A-3 |
| A-3, 12 Sep | First campaign: 5,833 CHNO structures up to 500 g/mol, 9 isotope-labelled ones left out. Rules for identity, isotopes and concentration | preparation, first campaign, identity | `reports/campaign-v1`, `identity-policy`, `isotope-census` | Final: 5,803 converged, 21 failed |
| A-4, 17 Sep | 270 CHNO structures of 500 to 700 g/mol | tier 2 | `reports/tier2-v1` (written at the start) | Final: 259 in v14 |
| A-5, 21 Sep | 284 conformers of 14 polymers. A correction of the same day replaces the checksum of its input list | polymers | `reports/polymer-v1`, `calculation-files/polymer-v1` | Final: 10 polymers used |
| A-6, 21 Sep | Compare two ways to get polyethylene values | route comparison A-6 | `reports/pe-route-comparison-a6` | Comparison only; extended by A-7 |
| A-7, 22 Sep | The same for seven polymers | route comparison A-7 | `reports/polymer-route-comparison-a7` | Comparison only; repeated for ten polymers in A-8 |
| A-8, 23 Sep | Partition and miscibility for the whole set, phases 8.0 to 8.4 | phase 8, 8.3, 8.4 | `calculation-files/phase8-v1`, `phase83-v1` | Method final; the 8.3 worker was replaced by A-9 |
| A-9, 23 Sep | The same work in chunks (phase 9). Surfaces for DISSOLVE's 69 common solvents | phase 9 | `calculation-files/phase9-v1`, `phase9-solvent-library-v1` | Final: `promotion-v1` |
| A-10, 24 Sep | 39 more solvents for the first 5,830 compounds (phase 10) | phase 10 | `calculation-files/phase10-v1` | Computed, never served; the release `promotion-ext39-v1` is not here |
| A-11, 6 Oct | 1,250 structures with halogens, up to 700 g/mol; the CHNO structures that finished late; readable folder names | halogens, supplement workers | `calculation-files/halogen-v1`, `newcontam-thermo-v1`, `promotion-v2-*.json` | Final: `promotion-v2` |
| A-12, 7 Oct | Three named sets of compounds: PFAS, brominated flame retardants, phthalates. The acids were first run as ions, then again as neutral molecules | named sets | `publication-sets/`, `inputs/publication_*` | Final: neutral results only, `promotion-v3` |
| A-13, 8 Oct | Cover at least 95% of what can be simulated: 1,887 structures, now also with S, P and Si and above 700 g/mol | coverage | `calculation-files/coverage-v1`, `coverage-thermo-v1`, `reports/coverage-v1`, `reports/plastchem-coverage-*` | Final: `promotion-v4` to `v14` |
| A-13, note of 10 Oct | How much several conformers would change the results | conformer study | none | Exploratory; nothing of it is served |
| A-13, note of 23 Oct | Partition values at 25 to 160 °C | temperature | none (the result is `src/dissolve/data/plastchem_partition_by_temperature.parquet`) | Final: served |

## Script families

703 files. "Data" means the family made something in the served release; "control" means it sent, watched, held or
retried jobs of a finished run; "check" means tests and audits; "study" means a side question whose results are not
served.

| Family | Files | Names | Status |
|---|---|---|---|
| Preparation, transport | 10 | `prepare_campaign*`, `verify_inputs`, `export_plastchem_*`, `orca-env.sh` | Data |
| Identity check | 8 | `geometry_identity`, `identity_campaign`, `hydrogen_identity`, `template_identity`, `apply_*_identity` | Data |
| Identity studies | 7 | `census_isotopes`, `characterize_*identity*`, `report_identity_policy` | Study behind the rules of A-3 |
| First tests (A-1) | 9 | `*a1*`, `*smoke*` | Check |
| Pilot (A-2) | 12 | `pilot_runner`, `*_pilot`, `adopt_pilot_results` | Data |
| First campaign (A-3) | 15 | `initialize_campaign`, `campaign_runner`, `stage_campaign_*`, `launch_campaign_*`, `submit_campaign_*` | Data |
| First campaign, running it | 14 | `*chunk_release*`, `*main01*`, `sample_*`, `*_research_capacity` | Control |
| Panel solvents | 11 | `*solvent_library*`, `inventory_thermodynamic_solvents` | Data: surfaces of the 32 solvents |
| First solvent/water predictions | 14 | `thermodynamic_*`, `export_*contaminant*`, `verify_opencosmo_campaign` | Superseded by phases 8 and 9 |
| Octanol/water comparison | 243 | names with `octanol`, `pubchem`, `comptox`, `opera`, `measured`; most end in a date | Check of the first campaign against measured values; one-off, see below |
| Tier 2 (A-4) | 14 | `*_tier2`, `tier2_runner` | Data |
| Tier 2, retries | 17 | `*tier2_time_limit*`, `test_tier2_*` | Control and check |
| Tier 2, solvent/water and octanol | 12 | `*tier2_thermodynamic*`, `*tier2_octanol*`, `*tier2_pubchem*` | Superseded by the supplement workers; check |
| Polymers (A-5) | 9 | `polymer_runner`, `*_polymer_remote`, `watch_polymer`, `audit_poly*_completion` | Data |
| Polymers, retries | 19 | `*polymer_time_limit*`, `*nitro*`, `rightsize_polymer_*` | Control and check |
| Route comparison A-6 | 2 | `compare_pe_routes_a6`, `pe_a6_existing_convention` | Study; pinned by A-7 |
| Route comparison A-7 | 5 | `run_a7_phased`, `a7_phased_unit`, `*a7_solvent_sensitivity`, `analyze_polymer_comparison_a7` | Study |
| Route comparison A-7, leftovers | 9 | `a7_generated/*`, `run_polymer_comparison_a7` | Superseded by `run_a7_phased` |
| Phase 8 (A-8) | 12 | `phase8_*`, `phase82_worker`, `prepare_phase8*`, `analyze_phase8*` | Method check; `phase8_lle` is still the solver of every later batch |
| Phase 8.3 | 18 | `*phase83*` | Superseded by phase 9 |
| Phase 8.4 | 2 | `*phase84*` | Superseded as a program; `build_phase9_release` imports it |
| Phase 9, workers and release (A-9) | 27 | `phase9_worker*`, `phase9_profiles`, `phase9_grid`, `phase9_tail_*`, `submit_phase9_*`, `build_phase9_release` | Data: `promotion-v1` |
| Phase 9, running it | 17 | `watch_phase9_*`, `phase9_sweep`, `phase9_*_probe`, `reconcile_phase9_*` | Control |
| Phase 9, job limits | 10 | `phase9_throttle_remote`, `_v2` to `_v10` | Control; each version replaced the one before |
| Phase 9, common solvents | 17 | `*phase9*solvent*`, `*common69*`, `*phase9_grid_*` | Data: surfaces of the 69 common solvents, in `opencosmo-outputs/` |
| Phase 9, tests | 18 | `test_phase9_*` | Check |
| Phase 10, first calibration (A-10) | 2 | `phase10_worker`, `submit_phase10_calibration_remote` | Superseded by `_v2`; the calibration failed |
| Phase 10, workers and release | 25 | `phase10_worker_v2`, `phase10_tail_*`, `prepare_phase10*`, `build_phase10_release` | Computed, not served |
| Phase 10, running it | 17 | `watch_phase10_*`, `observe_phase10_*`, `summarize_phase10_*` | Control |
| Phase 10, molar volumes | 11 | `*thermoml*`, `*phase10*volume*`, `build_molar_volume_data` | Input to phase 10; not served |
| Phase 10, tests | 12 | `test_phase10_*` | Check |
| Supplement workers | 10 | `supplement_*_worker`, `*supplement*`, `prepare_later_polymer_ensembles` | Data: every compound added after v1 |
| Halogens (A-11) | 13 | `*halogen*`, `drive_a11` | Data |
| Later compounds, thermodynamics (A-11, A-12) | 3 | `newcontam_*`, `compare_newcontam_gate` | Data |
| Named sets (A-12) | 8 | `publication_runner`, `*_publication`, `build_publication_inputs`, `neutral.sbatch` | Data |
| Coverage, choosing (A-13) | 5 | `plastchem_coverage`, `build_coverage_*` | Data |
| Coverage, ORCA | 8 | `coverage_runner`, `coverage.sbatch`, `prepare_coverage`, `stage_coverage`, `*_coverage_remote` | Data |
| Coverage, running it | 7 | `coverage_throttle`, `coverage_status`, `coverage_task_walltime`, `cpu_check*`, `gate_g1` | Control and check |
| Coverage, thermodynamics | 1 | `coverage_thermo` | Data |
| Temperature (A-13) | 4 | `temperature_*` | Data |
| Conformer study (A-13) | 19 | `conformer*` | Study |
| Releases | 4 | `build_promotion_*`, `contaminant_folder_names` | Data |
| Charge audit | 1 | `charge_audit` | Check of v2 |
| Copy to this repository | 2 | `mirror_campaign_to_dissolve`, `publish_publication_sets` | Do not run |

About the octanol/water comparison: the `run_*_handoff*`, `coordinate_*` and `wait_*` scripts only handed work from
one run to the next. They wait for programs that ended long ago, and some of them start work if run again. The rule
for what counts as a measured value changed while the comparison ran, so results from different days need not rest on
the same rule.

## Which scripts are pinned

57 of the 703 scripts are recorded by SHA-256 in another file of this repository. Changing one of them, even its
spacing, makes that record false. Manifests are under `calculation-files/` unless a full path is given.

| Record | Pins |
|---|---|
| `promotion-v2-manifest.json` | 23: the phase 9 workers, profiles, grid, tail and audit scripts, `phase9_throttle_remote_v2` to `_v4`, `build_phase9_release`, `build_phase84_release`, `phase8_lle` |
| `coverage-thermo-v1/*/batch.json` (17 batches), `newcontam-thermo-v1/*/batch.json` (6) | `phase8_lle`, `phase9_failure_policy`, `phase9_grid`, `phase9_profiles`, `phase9_worker_cpu`, `supplement_lle_worker`; batches t11 to t16 also `coverage_thermo` |
| `phase9-v1/production-clearance.json`, `tail-code-pins.json`, `recovery-code-pins.json` and other receipts there | The phase 9 workers, the scripts that sent the jobs, the throttle versions |
| `phase10-v1/calibration-clearance.json`, `staging-pins*.json`, `worker-pins*.json`, `tail-code-pins.json` | Both phase 10 workers, the phase 10 tail scripts, the shared phase 9 code |
| `phase8-v1/staging-pins.json`, `81-release.json` | `phase8_worker` |
| `phase83-v1/staging-pins.json` | `phase83_worker`, `phase83.sbatch` |
| `phase9-solvent-library-v1/staging-pins.json` | `phase9_solvent_runner`, `submit_phase9_solvents_remote` |
| `publication-sets/**/result.json` | `pilot_runner`, `campaign_runner`, `halogen_runner`, `publication_runner` |
| `reports/polymer-route-comparison-a7/dispatch.json` | `compare_pe_routes_a6`, `pe_a6_existing_convention` |
| `src/dissolve/data/plastchem_partition_by_temperature.parquet` (metadata) | `phase9_profiles` |
| Other scripts: `coverage_thermo`, `conformer_thermo`, `phase83_worker`, `phase9_worker*`, `verify_phase9_delivery` and three more | The code they load; they stop if it differs |

Some records name a version that is not in the folder, so they cannot be checked here:

- `supplement_partition_worker` in all 23 thermodynamics batches; the copy in `scripts/` is a different version.
- `newcontam_thermo` in its 6 batches, and `coverage_thermo` in batches t00 to t10.
- `phase8_lle`, `phase82_worker`, `submit_phase8_remote` and three `.sbatch` files in `phase8-v1/staging-pins.json`,
  `submit_phase83_remote` in `phase83-v1/staging-pins.json`, and `reconcile_phase9_failures_remote` in
  `phase9-v1/tail-code-pins.json`.

`calculation-files/` also holds the code as it was sent to the cluster. Of the files with the name of a script in
`scripts/` two differ from it: `phase83-v1/phase83_throttle_remote.py` and
`phase83-v1/submit_phase83_repair_remote.py`.

## Which reports are snapshots of a day

Nothing in `reports/` has been changed since it was added. These describe a state that has passed:

| Report | State it describes |
|---|---|
| `campaign-v1/ACTIVE-CHECK.md`, `FIRST-DAY.md`, `THROUGHPUT-STEER.md` | The first campaign on 13 and 14 September, while it ran |
| `campaign-v1/REPORT.md` | The counts are final. The last line, that the goal is not complete, is out of date |
| `identity-policy/REPORT.md`, `isotope-census/REPORT.md` | Before the rules were chosen; A-3 chose them |
| `thermodynamics-v1/PROGRESS.md` and `history/` | The first solvent/water predictions on 14 September |
| `opencosmo-verification-v1/REPORT.md` | A check of 12 molecules |
| `tier2-v1/REPORT.md` | The start of tier 2 |
| `final-panel-2026-09-21/REPORT.md` | The first campaign over 32 solvents, validation still running |
| `polymer-v1/REPORT.md` | The start of the polymer runs. It says no partition coefficients may be computed; A-8 lifted that |
| `charge-audit-2026-10-07/` | `promotion-v2` (7,160 compounds), before compounds with S, P and Si were added |
| `plastchem-coverage-*` | One folder per release from v3 on; only `plastchem-coverage-2026-10-24-v14` is current. `build_promotion_coverage` reads the first, `plastchem-coverage-2026-10-08` |

The two route comparisons (`pe-route-comparison-a6`, `polymer-route-comparison-a7`) are complete for the polymers they
name.

Outside `reports/`:

- `CONTAMINANT_METHODS_WORKFLOW.md` describes the first solvent/water work in sections 1 to 8 and the state of
  September after that. It says that halogens, S, P and Si are outside and that `promotion-v1` is served. Both have
  changed.
- `publication-sets/README.md` says that sulfur is outside the release and that some predictions are only there. Both
  were true before `promotion-v3` and A-13.
- `inputs/census/PLASTCHEM_READING_NOTES.md` is a note from before the campaign; the questions it leaves open were
  settled.

Reports that scripts or the charter name but that are not in this repository: `pilot-v1`, `progress-2026-09-14`,
`progress-2026-09-17`, `phase8-0-inventory`, `phase8-2026-09-23`, `phase83-2026-09-23`, `phase9-2026-09-23`,
`phase9-common-extension-proposal-2026-09-24`.
