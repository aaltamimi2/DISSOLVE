# Campaigns

Each folder here is the record of a finished calculation: the scripts that ran, what went in, what came out, and the
reports written at the time. It is kept so that a number in the application can be traced. It is not code to run or to
tidy. The application reads nothing from this folder; the data it uses are in `src/dissolve/data`.

- [plastchem-hpc](plastchem-hpc): the quantum-chemistry campaign behind the contaminant data. Structures from the
  PlastChem list, ORCA surfaces, openCOSMO-RS partition coefficients and miscibility. About 770 MB. Start with
  [plastchem-hpc-index.md](plastchem-hpc-index.md).
- [polymer-cosmo](polymer-cosmo): an earlier way to compute polymer partition values from stored Gaussian surfaces. The
  application does not use it. It has its own README and tests (`python -m pytest campaigns/polymer-cosmo`; most are
  skipped without the surfaces).
- [waste-pathway-film-case](waste-pathway-film-case): trial runs of the waste-pathway tool. A case study, a second feed,
  questions put to the agent, and stress tests, with their stored results.

## plastchem-hpc

- `plastchem-hpc/scripts` is a copy of the scripts of another repository, where the campaign was run. That repository's
  `mirror_campaign_to_dissolve.py` writes the copy again and overwrites any change made here, so a fix made only here is
  lost. A script deleted here comes back the same way.
- Do not run a formatter, an import sorter or a linter with fixes over this folder. 57 of the scripts are pinned: their
  SHA-256 is recorded in the manifests and receipts of the results they produced, or in another script that checks it
  before it starts. A few scripts also cut pieces out of other scripts at fixed lines of text. A change of one space
  breaks the link between a result and the code that made it.
- **Never run `publish_publication_sets.py`.** It rewrites `plastchem-hpc/publication-sets`, deletes every file there
  that it does not expect, then commits and pushes.
- Most of the other scripts need the campaign's storage and its computing cluster, and some submit, hold or cancel jobs.
  They cannot be rerun from a clone.
- Reports are left as written. Several are snapshots of a day and are out of date; the index says which.

## waste-pathway-film-case

- `results.json`, `figures/` and `agent_transcript.json` belong to the feed kept in `archive_published_feed` (8,000 t/yr
  of 60/20/10/10 LDPE/PET/nylon 6/EVOH) and are copies of the files there. `run_case_study.py` now defines another feed
  (12,000 t/yr of 40/25/20/15 HDPE/LDPE/PET/EVOH), so running it again would replace `results.json` with other numbers.
  `second_feed.json` holds results for that second feed.
- `fetch_melting_points.py` is the source of `src/dissolve/data/solvent_melting_points.json`.
