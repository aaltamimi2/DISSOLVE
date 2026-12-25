# DISSOLVE

DISSOLVE is an agent for planning the recycling of mixed plastics with solvents (STRAP: dissolve one polymer, filter
off the rest, precipitate, dry). You ask a question in plain language in a terminal. A language model chooses among 34
tools, and the tools take their numbers from data files in this repository or from a process simulation. The model
writes the answer, but the numbers in it come from the tools.

## Install and start

On Linux or macOS (on Windows, through WSL), from a clone:

    ./dissolve

The first run needs the network. It installs `uv` into `.tools/` if the machine has none, builds `.venv` (Python 3.11,
the versions in `uv.lock`, about 8 GB on Linux because of the CUDA build of torch) and `.venv-tea` (Python 3.12, about
0.7 GB), and downloads the literature models (about 2 GB). Later runs only start the agent.

A key for a language model is needed. Put it in the environment or in `~/.dissolve/credentials.env`:

| Key | Start with |
|---|---|
| `OPENROUTER_API_KEY` (default model) | `./dissolve` |
| `GOOGLE_API_KEY` | `./dissolve --model gemini` |
| `ANTHROPIC_API_KEY` | `./dissolve --model claude` |
| `META_MUSE_API_KEY` | `./dissolve --model muse` |

Other forms:

    ./dissolve doctor                        # what is installed, what is missing and where to get it
    ./dissolve --help                        # all options
    ./dissolve --once "Which solvents dissolve LDPE but not EVOH at 110 C?"     # one question; needs a key

Inside a session, `/solvents` sets which solvents are considered, `/process` shows the plant settings, `/literature`
sets how the literature is used, `/safety` prints the published hazard scoring, `/model` changes the model, `quit`
ends.

The tools also work from Python without a key. With `.venv/bin/python`:

    from dissolve.agent import dispatch
    dispatch("solubility_query", polymers=["LDPE", "EVOH"], solvents=["toluene"], temperatures=[110])

## What it can answer

- **Solubility**: which solvents dissolve a polymer at a temperature, and which dissolve one polymer and leave
  another.
- **Separation routes**: the order in which to take a mixed feed apart, and what drops out first on cooling.
- **Safety and greenness**: hazard cards for solvents, comparisons, and greener replacements in a route.
- **Cost and impact**: cost, emissions and energy of a plant, its sensitivities, and the best use of a whole waste
  stream.
- **Contaminants**: whether additives and other plastic chemicals go into the solvent or stay in the polymer.
- **Literature**: passages from a stored corpus on solvent recycling, and searches of outside sources.

## Where the data come from

The stored data are in `src/dissolve/data` (about 270 MB) and are read without a network.

- Solubility: calculated with COSMO-RS for 12 polymers and up to 990 solvents, 25 to 160 °C in steps of 5 °C.
- Hansen parameters: 1,180 solvents and 466 polymer records.
- Safety: PubChem hazard statements (a dated snapshot), harmonised EU classifications, the GSK and CHEM21 solvent
  guides and GreenSolventDB.
- Contaminants: partition coefficients and miscibility for 8,903 compounds, nearly all from the PlastChem list,
  calculated with ORCA and openCOSMO-RS (the record is in `campaigns/plastchem-hpc`), and a curated workbook of 26 PFAS
  and 8 phthalates.
- Process results: plants already simulated, so common cases need no new simulation (see the limits below).
- Literature: 89 documents, cut into passages.

## Where things are

`src/dissolve`, by subject:

- agent loop and models: `agent`, `prompt`, `providers`, `models`, `tool_inputs`, `tool_results`, `answer_text`,
  `contracts`, `calculate`
- terminal: `cli`, `terminal_picker`, `process_sheet`, `logp_command`, `doctor`, `session*`
- solubility: `thermodynamics`, `solubility_table`, `polymer_screens`, `data_scope`, `analysis` (Hansen, glass
  transition)
- separation routes: `separation`, `precipitation_order`, `getter_cycle`
- safety and greenness: `safety`, `safety_snapshot`, `pubchem_readers`, `chem21`, `green_screens`
- cost and impact: `tea*` (`tea_worker` runs in `.venv-tea`), `waste_pathway*`, `figure_support` (their plots)
- contaminants: `contaminants`, `contaminant_*`, `plastchem_store`, `plastchem_release`, `cosmo_logp`,
  `cosmo_workers/`
- literature: `research`, `corpus`, `corpus_papers`, `document_parse`, `literature_sources`, `passage_ranking`,
  `pair_reranker`, `strict_check`, `rag90_search`

Elsewhere: `tests/`; `scripts/` redraws the plots of the latest waste-pathway and sensitivity results; `campaigns/` is
the record of the calculations behind some of the data ([campaigns/README.md](campaigns/README.md));
`FUTURE_FEATURES.md` lists work not done yet.

## Tests

    ./dissolve test tests/test_calculate.py  # one file, a few seconds
    ./dissolve test                          # everything, a few minutes

The tests use no network and no keys. Those that need something absent, such as the process model, are skipped.

## Known limits

- Cost and impact need `.venv-tea` and the plastics process model (version 0.1.4) in `vendor/plastics` or
  `DISSOLVE_PLASTICS_PATH`. That version is not public and not in this repository. Without it `evaluate_process`,
  `rank_landscape` and `tea_tornado` refuse, also for plants whose results are stored, and so does
  `optimize_waste_pathway` when there is a wash to cost.
- Searching the literature corpus needs the downloaded literature models.
- Partition coefficients for a new molecule need ORCA 6, openCOSMO-RS and Open Babel. The stored compounds do not.
- Google Scholar and Google Patents searches need `SERPAPI_KEY`, Web of Science `WOS_STARTER_API_KEY` and PatentsView
  `PATENTSVIEW_API_KEY`. arXiv needs none.
- Plots are drawn by any Python on the machine that has matplotlib: `.venv-tea` does, `.venv` does not.
- Solubilities and partition coefficients are calculated, not measured. Use them to choose what to test.
