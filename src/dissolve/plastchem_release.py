"""Promote a sealed PlastChem openCOSMO-RS release into DISSOLVE's asset. The one writer of that asset; the
contaminant screens only read it.

    python -m dissolve.plastchem_release /mnt/r/plastchem-euler/promotion-v1 [--extension RELEASE ...] [--preview]
    (writes data/plastchem_opencosmo.duckdb)

An extension release adds solvents computed later for the same contaminants and polymers, such as the 39 common
solvents beyond the 32-solvent panel. The asset serves the union.

The contaminant families a user can search by ("phthalates", "antioxidants") are built from the PlastChem workbook
and checked against that asset:

    python -m dissolve.plastchem_release --families plastchem_db_v1.0.xlsx   (writes data/plastchem_families.json)

The temperature extension (logP at 25-160 °C, A-13, 2026-10-23) is packed from a release cut against that asset:

    python -m dissolve.plastchem_release --temperature /mnt/r/plastchem-euler/releases/temperature/partition_by_temperature.duckdb
    (writes data/plastchem_partition_by_temperature.parquet)
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import duckdb

from .contaminant_search import elements_of, in_element_order
from .plastchem_store import (
    _LOGP_GRID_C, _MISCIBLE_BASIS, _PLASTCHEM_ASSET, _PLASTCHEM_FAMILIES, _PLASTCHEM_TEMPERATURE_ASSET,
    _SERVED_CONVENTION, _key,
)


# Plastic additives are asked about by abbreviation ("does DEHP leach"), and PlastChem names them in full. Each
# abbreviation maps by CAS number to the release's own entry (checked by name when this list was made, 2026-09-24;
# the flame retardants from TBBPA on by CAS and name on 2026-10-08, promotion-v5); an abbreviation whose CAS the
# release lacks adds nothing. Ambiguous ones (DOP, NP, TPP) are left out on purpose, and HBCDD too: its generic CAS
# is one isomer's.
_ABBREVIATIONS = {
    "DEHP": "117-81-7", "DBP": "84-74-2", "BBP": "85-68-7", "BBzP": "85-68-7", "DINP": "20548-62-3",
    "DIDP": "26761-40-0", "DEP": "84-66-2", "DMP": "131-11-3", "DIBP": "84-69-5", "DEHA": "103-23-1",
    "DEHT": "6422-86-2", "DOTP": "6422-86-2", "DINCH": "166412-78-8", "ATBC": "77-90-7", "TOTM": "3319-31-1",
    "BPA": "80-05-7", "BPF": "620-92-8", "BHT": "128-37-0", "Irganox 1076": "2082-79-3", "Tinuvin P": "2440-22-4",
    "Chimassorb 81": "1843-05-6", "TXIB": "6846-50-0",
    "TBBPA": "79-94-7", "TBBPA-DBPE": "21850-44-2", "BDE-209": "1163-19-5", "decaBDE": "1163-19-5",
    "BTBPE": "37853-59-1", "BADGE": "1675-54-3", "TPHP": "115-86-6",
}


def _checked(release: Path, allow_preview: bool) -> dict[str, Any]:
    """The release's manifest, once every file matches it and the release is complete (or a preview is allowed)."""
    manifest = json.loads((release / "manifest.json").read_text())
    for name, entry in manifest["files"].items():
        if hashlib.sha256((release / name).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name} does not match the release manifest")
    if manifest.get("status") != "complete" and not allow_preview:
        raise ValueError(f"release status is {manifest.get('status')!r}, not complete")
    return manifest


def _same_inputs(base: Path, extension: Path) -> None:
    """An extension must describe the same contaminants and polymers as the base; gzip headers may differ."""
    for name, read in (("contaminants.csv.gz", lambda p: gzip.decompress(p.read_bytes())),
                       ("polymer-product-map.csv", lambda p: p.read_bytes())):
        if read(extension / name) != read(base / name):
            raise ValueError(f"{extension.name}/{name} differs from the base release's")


def promote_opencosmo_release(
    release: str | Path, out: str | Path | None = None, *, allow_preview: bool = False,
    extensions: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Build the PlastChem asset from a campaign release and any extension releases. Every file must match its release
    manifest, and a partial preview is refused unless allow_preview (development only; the asset then says so). An
    extension must carry the same contaminants and polymer map, and may add only solvents no other release serves."""
    release, target = Path(release), Path(out or _PLASTCHEM_ASSET)
    releases = [release, *map(Path, extensions)]
    manifests = [_checked(path, allow_preview) for path in releases]
    served: dict[str, str] = {}
    for path in releases:
        if path != release:
            _same_inputs(release, path)
        solvents = {row[0] for row in duckdb.connect().execute(
            "SELECT DISTINCT product_solvent_key FROM read_parquet(?)", [str(path / "partition.parquet")]).fetchall()}
        repeated = sorted(solvents & served.keys())
        if repeated:
            raise ValueError(f"{path.name} repeats solvents {served[repeated[0]]} already serves: {', '.join(repeated)}")
        served.update(dict.fromkeys(solvents, path.name))
    part = [str(path / "partition.parquet") for path in releases]
    lle = [str(path / "binary-lle.parquet") for path in releases]
    tmp = target.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    con.execute(
        """CREATE TABLE contaminants AS SELECT CAST(row_number() OVER (ORDER BY input_inchikey) AS INTEGER) AS id,
               input_inchikey AS inchikey, name, NULLIF(smiles, '') AS smiles,
               NULLIF(cas, '') AS cas, NULLIF(plastchem_id, '') AS plastchem_id,
               TRY_CAST(molecular_weight_g_mol AS DOUBLE) AS molecular_weight, tier,
               campaign_status_at_snapshot AS status, NULLIF(perceived_inchikey, '') AS perceived_inchikey,
               NULLIF(COALESCE(NULLIF(failure_mode, ''), NULLIF(exclusion_reason, '')), '') AS reason,
               input_inchikey IN (SELECT DISTINCT input_inchikey FROM read_parquet(?, union_by_name=true)) AS computed
           FROM read_csv_auto(?, all_varchar=true)""",
        [part, str(release / "contaminants.csv.gz")],
    )
    con.execute(
        """CREATE TABLE partition AS SELECT c.id, product_solvent_key AS solvent, campaign_polymer AS polymer,
               max(logP_concentration) FILTER (WHERE convention = 'normalized') AS logp,
               max(logP_concentration) FILTER (WHERE convention = 'existing') AS logp_existing,
               max(r.status) FILTER (WHERE convention = 'normalized') AS status
           FROM read_parquet(?, union_by_name=true) r JOIN contaminants c ON c.inchikey = r.input_inchikey
           GROUP BY ALL ORDER BY c.id, polymer, solvent""",
        [part],
    )
    con.execute(
        """CREATE TABLE lle AS SELECT c.id, product_solvent_key AS solvent, lower(temperature_regime) AS regime,
               temperature_K - 273.15 AS temperature_c, r.status, value_validated AS validated,
               solute_wt_percent_solubility AS wt_percent, CASE WHEN value_validated THEN above_15_wt_percent END AS miscible
           FROM read_parquet(?, union_by_name=true) r JOIN contaminants c ON c.inchikey = r.input_inchikey
           ORDER BY c.id, solvent, regime""",
        [lle],
    )
    con.execute(
        """CREATE TABLE polymers AS SELECT product_polymer_key AS product, campaign_polymer AS campaign,
               shared_model_multiple_materials AS shared_model, conformer_count AS conformers,
               legacy_solubility_available AS legacy_grid, mapping_note AS note
           FROM read_csv_auto(?)""",
        [str(release / "polymer-product-map.csv")],
    )
    elements = _release_elements([smiles for (smiles,) in con.execute(
        "SELECT smiles FROM contaminants WHERE computed AND smiles IS NOT NULL").fetchall()])
    rows = con.execute("SELECT id, inchikey, name, cas, plastchem_id, perceived_inchikey FROM contaminants").fetchall()
    # a row lists every PlastChem entry it serves, a salt served through its neutral parent too (A-13); it answers to
    # each ID on its own, and to its whole CAS field and each number in it: PlastChem joins several with ";"
    # (Tetrabromobisphenol A is "25639-54-7;79-94-7", and 79-94-7 alone found nothing)
    aliases = {(_key(value), cid) for cid, inchikey, name, cas, pid, perceived in rows
               for value in (name, cas, *_cas_numbers(cas), inchikey, perceived, *(f"plastchem {i}" for i in _ids(pid)))
               if value}
    holders: dict[str, set[int]] = collections.defaultdict(set)
    for cid, _, _, cas, _, _ in rows:
        for number in _cas_numbers(cas):
            holders[number].add(cid)
    shared = sorted(cas for cas in set(_ABBREVIATIONS.values()) if len(holders.get(cas, ())) > 1)
    if shared:
        raise ValueError(f"an abbreviation's CAS number names more than one contaminant: {', '.join(shared)}")
    by_cas = {number: next(iter(cids)) for number, cids in holders.items() if len(cids) == 1}
    abbreviations = {(_key(abbr), by_cas[cas]) for abbr, cas in _ABBREVIATIONS.items() if cas in by_cas}
    aliases |= abbreviations
    ids = {inchikey: cid for cid, inchikey, *_ in rows}
    # a family keeps its name: a release alias that would also name one ("phthalate", a PlastChem ion entry served
    # through phthalic acid) is withheld rather than made ambiguous
    families = {_key(value) for spec in _FAMILY_SPECS for value in (spec["name"], spec["term"], *spec["aliases"])}
    withheld: set[str] = set()
    labels = _publication_labels(release, ids, aliases, families, withheld)
    aliases |= labels
    parents = _parent_aliases(release, ids, aliases, families, withheld)
    aliases |= parents
    con.execute("CREATE TABLE aliases (alias VARCHAR, id INTEGER)")
    con.executemany("INSERT INTO aliases VALUES (?, ?)", sorted(aliases))
    statuses = [manifest.get("status") for manifest in manifests]
    meta = {
        "release_status": next((status for status in statuses if status != "complete"), "complete"),
        "cohort_sha256": manifests[0].get("cohort_sha256"),
        "manifest_sha256": hashlib.sha256((release / "manifest.json").read_bytes()).hexdigest(),
        "releases": json.dumps([
            {"release": path.name, "status": status,
             "manifest_sha256": hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest(),
             "solvents": sum(name == path.name for name in served.values())}
            for path, status in zip(releases, statuses)]),
        "served_convention": _SERVED_CONVENTION, "miscibility_basis": _MISCIBLE_BASIS,
        "logp_temperature_c": "25.0", "parameterization": "openCOSMO-RS 24a",
        "abbreviations": str(len(abbreviations)), "elements": ",".join(elements),
        "publication_labels": str(len(labels)), "parent_aliases": str(len(parents)),
        "aliases_withheld_as_family_names": ", ".join(sorted(withheld)),
    }
    con.execute("CREATE TABLE metadata (key VARCHAR, value VARCHAR)")
    con.executemany("INSERT INTO metadata VALUES (?, ?)", sorted(meta.items()))
    counts = dict(zip(("contaminants", "computed", "partition", "lle", "solvents"), con.execute(
        """SELECT (SELECT count(*) FROM contaminants), (SELECT count(*) FROM contaminants WHERE computed),
                  (SELECT count(*) FROM partition), (SELECT count(*) FROM lle),
                  (SELECT count(DISTINCT solvent) FROM partition)""").fetchone()))
    con.close()
    tmp.replace(target)
    return {**counts, **meta, "asset": str(target)}


def promote_temperature_release(
    release: str | Path, out: str | Path | None = None, *, served: str | Path | None = None,
) -> dict[str, Any]:
    """Pack a cut of the temperature extension (partition_by_temperature.duckdb: logP x 100 at 25-160 °C) into the
    asset the screens read. The cut must name the served asset it was made against (its served_db_sha256), only
    contaminants that asset computed (once final, every one), the grid's 28 temperatures, and every solvent and polymer
    for each contaminant.
    The integers are copied unchanged, keyed by InChIKey and sorted by it so a few contaminants read a few row groups,
    and zstd-compressed: release 2 went from 141 MB of DuckDB to 21 MB. The copy is checked against the cut, row for
    row, before it replaces the asset."""
    import tempfile

    release = Path(release)
    served, target = Path(served or _PLASTCHEM_ASSET), Path(out or _PLASTCHEM_TEMPERATURE_ASSET)
    spill = tempfile.TemporaryDirectory(prefix="plastchem-temperature-")
    con = duckdb.connect()
    # sorting 48 M rows under DuckDB's default limit (80% of RAM) was killed on a 16 GB machine; a cap spills instead
    con.execute("SET memory_limit = '3GB'")
    con.execute("SET threads = 8")
    con.execute(f"SET temp_directory = '{spill.name}'")
    con.execute(f"ATTACH '{release}' AS r (READ_ONLY)")
    con.execute(f"ATTACH '{served}' AS s (READ_ONLY)")
    meta = dict(con.execute("SELECT key, value FROM r.metadata").fetchall())
    served_sha = hashlib.sha256(served.read_bytes()).hexdigest()
    if meta.get("served_db_sha256") != served_sha:
        raise ValueError(f"{release.name} was cut against served asset {meta.get('served_db_sha256')}, not "
                         f"{served.name} ({served_sha})")
    temperatures = sorted(t for (t,) in con.execute(
        "SELECT DISTINCT temperature_c FROM r.partition_by_temperature").fetchall())
    if tuple(temperatures) != _LOGP_GRID_C:
        raise ValueError(f"{release.name} has temperatures {temperatures}, not 25-160 °C in 5 °C steps")
    strays = con.execute(
        """SELECT count(DISTINCT id) FROM r.partition_by_temperature
           WHERE id NOT IN (SELECT id FROM s.contaminants WHERE computed)""").fetchone()[0]
    if strays:
        raise ValueError(f"{release.name} has {strays} contaminants the served asset did not compute")
    polymers = {p for (p,) in con.execute("SELECT DISTINCT polymer FROM r.partition_by_temperature").fetchall()}
    solvents = {s for (s,) in con.execute("SELECT DISTINCT solvent FROM r.partition_by_temperature").fetchall()}
    unknown = sorted(polymers - {p for (p,) in con.execute("SELECT campaign FROM s.polymers").fetchall()}) + sorted(
        solvents - {s for (s,) in con.execute("SELECT DISTINCT solvent FROM s.partition").fetchall()})
    if unknown:
        raise ValueError(f"{release.name} names polymers or solvents the served asset lacks: {', '.join(unknown)}")
    grid = len(polymers) * len(solvents) * len(temperatures)
    # every contaminant has each (polymer, solvent, temperature) once: its row count and the sum of its cells' hashes
    # equal the full grid's (a distinct count per contaminant ran out of memory on 48 M rows)
    full = con.execute(
        """SELECT sum(hash(p, s, t)::HUGEINT) FROM (SELECT DISTINCT polymer AS p FROM r.partition_by_temperature),
               (SELECT DISTINCT solvent AS s FROM r.partition_by_temperature),
               (SELECT DISTINCT temperature_c AS t FROM r.partition_by_temperature)""").fetchone()[0]
    short = con.execute(
        f"""SELECT count(*) FROM (SELECT id, count(*) AS n, sum(hash(polymer, solvent, temperature_c)::HUGEINT) AS h
                                 FROM r.partition_by_temperature GROUP BY id) WHERE n <> {grid} OR h <> ?""",
        [full]).fetchone()[0]
    if short:
        raise ValueError(f"{short} contaminants in {release.name} lack part of the {grid}-cell grid")
    # every contaminant served has logP at 25-160 °C once the run is final (owner, 2026-10-24: "every contaminant
    # released should have 25-160C"): a final cut holds exactly the contaminants the served asset computed, so it lacks
    # none and names none as outside the run (served_not_in_run); a partial cut may name only contaminants it lacks
    declared = set(json.loads(meta.get("served_not_in_run") or "[]"))
    lacking = {key for (key,) in con.execute(
        """SELECT inchikey FROM s.contaminants WHERE computed
           AND id NOT IN (SELECT DISTINCT id FROM r.partition_by_temperature)""").fetchall()}
    if meta.get("status") == "final" and (lacking or declared):
        raise ValueError(f"{release.name} is final but lacks {len(lacking)} of the contaminants the served asset "
                         f"computed and names {len(declared)} as outside the run; a final cut has every one")
    if not declared <= lacking:
        raise ValueError(f"{release.name} ({meta.get('status')}) names {len(declared)} served contaminants as outside the "
                         f"run but lacks {len(lacking)}")
    boiling = dict(con.execute("SELECT solvent, normal_boiling_point_c FROM r.solvents").fetchall())
    if set(boiling) != solvents:
        raise ValueError(f"{release.name}'s solvents table does not list its {len(solvents)} solvents")
    info = {**meta, "release_file": release.name, "release_sha256": hashlib.sha256(release.read_bytes()).hexdigest(),
            "solvent_boiling_points_c": json.dumps(boiling, sort_keys=True), "logp_grid_c": json.dumps(temperatures)}
    kv = ", ".join(f"'{key}': '{str(value).replace(chr(39), chr(39) * 2)}'" for key, value in sorted(info.items()))
    tmp = target.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    digest = "count(*), bit_xor(hash(id, polymer, solvent, temperature_c, logp_x100, above_boiling_point)), " \
             "sum(hash(id, polymer, solvent, temperature_c, logp_x100, above_boiling_point)::HUGEINT)"
    try:
        con.execute(
            f"""COPY (SELECT c.inchikey, p.id, p.polymer, p.solvent, p.temperature_c, p.logp_x100, p.above_boiling_point
                      FROM r.partition_by_temperature p JOIN s.contaminants c USING (id)
                      ORDER BY c.inchikey, p.polymer, p.solvent, p.temperature_c)
                TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 19, ROW_GROUP_SIZE 1048576,
                            KV_METADATA {{{kv}}})""")
        packed = con.execute(f"SELECT {digest} FROM read_parquet('{tmp}')").fetchone()
        if packed != con.execute(f"SELECT {digest} FROM r.partition_by_temperature").fetchone():
            raise ValueError(f"the packed copy of {release.name} differs from it")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        con.close()
        spill.cleanup()
    tmp.replace(target)
    return {"asset": str(target), "rows": packed[0], "contaminants": int(meta["contaminants"]),
            "release": meta.get("release"), "status": meta.get("status"), "bytes": target.stat().st_size,
            "release_sha256": info["release_sha256"], "served_db_sha256": served_sha}


def _ids(value: str | None) -> list[str]:
    """The PlastChem IDs of a release row ("221;4410" lists two entries)."""
    return [part.strip() for part in str(value or "").replace(",", ";").split(";") if part.strip()]


def _cas_numbers(value: str | None) -> list[str]:
    """The CAS numbers of a release row ("25639-54-7;79-94-7" holds two)."""
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def _release_labels(path: Path, what: str, ids: dict[str, int], aliases: set[tuple[str, int]],
                    families: set[str] = frozenset(), withheld: set[str] | None = None) -> set[tuple[str, int]]:
    """Aliases a release carries in a table (columns alias, input_inchikey, offered; label optional), each resolved to
    the structure the release serves for it. Rows the release does not offer add nothing; a row naming a structure the
    release lacks, or an alias that another entry already answers to, is refused rather than made ambiguous; an alias
    that is a contaminant family's name (`families`) is withheld and recorded in `withheld`."""
    if not path.is_file():
        return set()
    import csv

    taken: dict[str, set[int]] = {}
    for alias, cid in aliases:
        taken.setdefault(alias, set()).add(cid)
    out = set()
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["offered"] != "yes":
                continue
            label = row.get("label") or row["alias"]
            if row["input_inchikey"] not in ids:
                raise ValueError(f"{what} {label!r} names {row['input_inchikey']}, which the release lacks")
            key, cid = _key(row["alias"]), ids[row["input_inchikey"]]
            if key in families:
                if withheld is not None:
                    withheld.add(row["alias"])
                continue
            if taken.get(key, {cid}) != {cid}:
                raise ValueError(f"{what} {row['alias']!r} would also name another contaminant")
            out.add((key, cid))
            taken.setdefault(key, set()).add(cid)
    return out


def _publication_labels(release: Path, ids: dict[str, int], aliases: set[tuple[str, int]],
                        families: set[str] = frozenset(), withheld: set[str] | None = None) -> set[tuple[str, int]]:
    """The labels and CAS numbers of a paper's compound sets (Zhou et al. 2026: "PFOS", "NaDoDFNt", "DECA"), from the
    release's publication-labels.csv; a salt the paper lists is its parent acid. A label naming a class or a mixture is
    listed but not offered."""
    return _release_labels(release / "publication-labels.csv", "publication label", ids, aliases, families, withheld)


def _parent_aliases(release: Path, ids: dict[str, int], aliases: set[tuple[str, int]],
                    families: set[str] = frozenset(), withheld: set[str] | None = None) -> set[tuple[str, int]]:
    """The names and CAS numbers of PlastChem entries served through their computed neutral parent (a salt, an ion, a
    hydrate: "Potassium laurate" finds lauric acid), from the release's parent-aliases.csv (A-13)."""
    return _release_labels(release / "parent-aliases.csv", "parent alias", ids, aliases, families, withheld)


def _release_elements(smiles: Sequence[str]) -> list[str]:
    """The elements the computed compounds are built from, C, H, N and O first."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    found: set[str] = set()
    for mol in map(Chem.MolFromSmiles, smiles):
        if mol is not None:
            found |= elements_of(mol)
    return in_element_order(found)


# --- Contaminant families. Nobody knows the names of thousands of contaminants, so a user can ask for a family by a plain
# name. Most families are PlastChem's own chemical groups (columns of the workbook's "Full database" sheet). Where the
# plain name needs it, a structure narrows the group: slip agents are its fatty amides, not formamide. PlastChem has no
# antioxidant or UV-stabilizer group, and its function labels are no substitute ("Antioxidant" also tags methanol and
# acetic acid), so those two families are structural classes. Examples must resolve as typed, because a user who
# reads one in the family picker will type it.

_SMARTS = {
    # antioxidants: a phenol with an ortho tert-alkyl or cycloalkyl group, a diarylamine, an N,N'-disubstituted
    # p-phenylenediamine, a 2,2,4-trimethyl-1,2-dihydroquinoline, a gallate, a chromanol (tocopherols), a benzofuranone
    # lactone, and the phosphite and thioester secondary antioxidants
    "hindered_phenol": "[OX2H]c1c([CX4;H0]([CH3])([CH3])[#6;!$(c1ccc([OX2H])cc1);!$(c1ccccc1[OX2H])])cccc1",
    "cycloalkyl_phenol": "[OX2H]c1c([CX4;R1;$([CH1]),$([CH0][CH3])]([#6;R1])[#6;R1])cccc1",
    "diarylamine": "[NX3H1](c1ccccc1)c1ccccc1",
    "phenylenediamine": "[NX3H1;!$(NC=O)]([#6;!$(C=O)])c1ccc(cc1)[NX3H1;!$(NC=O)][#6;!$(C=O)]",
    "dihydroquinoline": "[CX4]1([CH3])([CH3])[CX3]=[CX3]([CH3])c2ccccc2[NX3H]1",
    "gallate": "[OX2H]c1c([OX2H])cc(cc1[OX2H])C(=O)O[#6]",
    "chromanol": "[OX2H]c1ccc2O[CX4]([CH3])CCc2c1",
    "benzofuranone": "O=C1Oc2ccccc2C1c1ccccc1",
    "phosphite": "[PX3](Oc)(O[#6])O[#6]",
    "thiodipropionate": "O=C(O[#6])CC[SX2]CCC(=O)O[#6]",
    # what those patterns also catch that is not an antioxidant: dyes, pigment acids and nitro intermediates (a
    # bisphenol's isopropylidene bridge is not the tert-alkyl group of a hindered phenol; see above)
    "anthraquinone": "O=C1c2ccccc2C(=O)c2ccccc12",
    "ring_aryl_ketone": "c[CX3;R](=O)[#6,#7]",
    "azo": "[#6]N=N[#6]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "nitroso": "[#6][NX2]=O",
    "aryl_acid": "c[CX3](=O)[OX2H1]",
    "dimethylaminoaryl": "c[NX3]([CH3])[CH3]",
    # UV stabilizers: 2-(2-hydroxyphenyl) benzotriazoles and triazines, 2-hydroxybenzophenones, hindered-amine light
    # stabilizers (2,2,6,6-tetramethylpiperidines), cyanoacrylates, oxanilides, aryl salicylates, benzylidene malonates
    "benzotriazole_uva": "[OX2H]c1ccccc1-n1nc2ccccc2n1",
    "triazine_uva": "[OX2H]c1ccccc1-c1ncncn1",
    "hydroxybenzophenone": "[OX2H]c1ccccc1[CX3;!R](=O)c1ccccc1",
    "hals": "[CX4]1([CH3])([CH3])[CX4][CX4][CX4][CX4]([CH3])([CH3])[NX3]1",
    "cyanoacrylate": "N#C[CX3](=[CX3](c)c)C(=O)O[#6]",
    "oxanilide": "c[NH]C(=O)C(=O)[NH]c",
    "aryl_salicylate": "[OX2H]c1ccccc1C(=O)Oc1ccccc1",
    "benzylidene_malonate": "O=C(O[#6])C(=[CH]c1ccccc1)C(=O)O[#6]",
    "benzophenone": "c1ccccc1[CX3;!R](=O)c1ccccc1",
    # phthalates: a benzene-1,2-dicarboxylate diester whose ring carries nothing else (not a trimellitate, a
    # tetrahalophthalate or a fused-ring dicarboxylate)
    "ortho_phthalate_diester": "[#6;!$(C=O)]OC(=O)[c;R1]1[c;R1](C(=O)O[#6;!$(C=O)])[cH;R1][cH;R1][cH;R1][cH;R1]1",
    # a benzene ring fused to a thiazole (N-C-S) ring, aromatic or as the 2(3H)-thione; not 1,2-benzisothiazole
    "benzothiazole": "c1ccc2c(c1)[#7]~[#6]~[#16]2",
}
_ANTIOXIDANT = ("hindered_phenol", "cycloalkyl_phenol", "diarylamine", "phenylenediamine", "dihydroquinoline",
                "gallate", "chromanol", "benzofuranone", "phosphite", "thiodipropionate")
_NOT_ANTIOXIDANT = ("anthraquinone", "ring_aryl_ketone", "azo", "nitro", "nitroso", "aryl_acid", "dimethylaminoaryl",
                    "benzotriazole_uva", "triazine_uva")
_UV = ("benzotriazole_uva", "triazine_uva", "hydroxybenzophenone", "hals", "cyanoacrylate", "oxanilide",
       "aryl_salicylate", "benzylidene_malonate")

# name, the term a question uses, aliases, what it holds, and how membership is decided: a PlastChem group ("group"),
# or outside it a structure of which any matches ("or_any"), structures of which any ("any") or all ("all") must match
# and none ("none") may, elements the structure must contain ("elements"), and a minimum carbon count.
_FAMILY_SPECS: tuple[dict[str, Any], ...] = (
    # PlastChem's orthophthalates group leaves out ortho-phthalate diesters such as bis(2-ethylbutyl) phthalate
    {"name": "Phthalates", "term": "phthalates", "group": "orthophthalates", "or_any": ("ortho_phthalate_diester",),
     "aliases": ("phthalate", "phthalate esters", "phthalate plasticizers", "ortho-phthalates", "orthophthalates",
                 "o-phthalates"),
     "description": "ortho-phthalate plasticizers", "examples": ("DEHP", "DBP", "BBP")},
    {"name": "Terephthalates", "term": "terephthalates", "group": "isophthalates_terephthalates_trimellitates",
     "aliases": ("terephthalate", "terephthalate esters", "isophthalates", "trimellitates"),
     "description": "terephthalate, isophthalate and trimellitate esters",
     "examples": ("DEHT", "Dimethyl terephthalate", "Dibutyl terephthalate")},
    {"name": "Bisphenols", "term": "bisphenols", "group": "bisphenols",
     "aliases": ("bisphenol analogues", "bisphenol analogs"),
     "description": "bisphenol A and its analogues", "examples": ("BPA", "BPF", "Bisphenol B")},
    {"name": "Alkylphenols", "term": "alkylphenols", "group": "alkylphenols",
     "aliases": ("alkylphenol", "alkyl phenols"),
     "description": "butyl-, octyl- and nonylphenols and their ethoxylates",
     "examples": ("4-Nonylphenol", "4-tert-Octylphenol", "4-tert-Butylphenol")},
    {"name": "Antioxidants", "term": "antioxidants", "any": _ANTIOXIDANT, "none": _NOT_ANTIOXIDANT,
     "aliases": ("antioxidant", "phenolic antioxidants", "hindered phenols", "aminic antioxidants"),
     "description": "hindered-phenol, aminic, phosphite and thioester antioxidants, gallates and tocopherols",
     "examples": ("BHT", "2,4-Di-tert-butylphenol", "Alpha-Tocopherol")},
    {"name": "UV stabilizers", "term": "UV stabilizers", "any": _UV,
     "aliases": ("uv stabilizer", "uv stabilisers", "uv stabiliser", "uv-stabilizers", "uv absorbers", "uv absorber",
                 "light stabilizers", "uv filters"),
     "description": "benzotriazole, triazine and benzophenone UV absorbers and hindered-amine light stabilizers",
     "examples": ("UV-328", "Tinuvin P", "Octabenzone")},
    {"name": "Benzophenones", "term": "benzophenones", "group": "acetophenones_benzophenones", "all": ("benzophenone",),
     "aliases": ("benzophenone derivatives",),
     "description": "benzophenone photoinitiators and UV absorbers",
     "examples": ("Benzophenone", "Oxybenzone", "4-Methylbenzophenone")},
    {"name": "Aromatic amines", "term": "aromatic amines", "group": "aromatic_amines",
     "aliases": ("aromatic amine", "primary aromatic amines", "arylamines"),
     "description": "primary aromatic amines",
     "examples": ("4,4'-Methylenedianiline", "o-Toluidine", "2,4-Diaminotoluene")},
    {"name": "Slip agents", "term": "slip agents", "group": "aliphatic_primary_amides", "min_carbons": 12,
     "aliases": ("slip agent", "slip additives", "fatty acid amides", "fatty amides"),
     "description": "fatty acid amides", "examples": ("Erucamide", "Oleamide", "Octadecanamide")},
    {"name": "Salicylates", "term": "salicylates", "group": "salicylate_esters", "aliases": ("salicylate esters",),
     "description": "salicylate esters", "examples": ("Methyl salicylate", "Homosalate", "2-Ethylhexyl salicylate")},
    {"name": "Parabens", "term": "parabens", "group": "parabens", "aliases": ("paraben", "4-hydroxybenzoates"),
     "description": "4-hydroxybenzoate esters", "examples": ("Methylparaben", "Propylparaben", "Butylparaben")},
    # A-13 (2026-10-08): families of the coverage campaign's sulfur, phosphorus and silicon compounds, each added once
    # three of its members were computed and named
    # PlastChem flags salts by their counter-ion too (melamine phosphate): the structure served must hold the element
    {"name": "Organophosphates", "term": "organophosphates", "group": "organophosphates", "elements": ("P",),
     "aliases": ("organophosphate", "organophosphorus compounds", "phosphate esters", "organophosphate esters"),
     "description": "phosphate, phosphonate, phosphinate and phosphite esters and acids, phosphine oxides, phosphines "
                    "and phosphoramides",
     "examples": ("Dimethyl methylphosphonate", "Vinylphosphonic acid", "Ethyl dihydrogen phosphate")},
    {"name": "Siloxanes and silanes", "term": "siloxanes and silanes", "group": "silanes_siloxanes_silicones",
     "elements": ("Si",),
     "aliases": ("siloxanes", "siloxane", "silanes", "silane", "organosilicon compounds", "organosilanes"),
     "description": "silanes, siloxanes and silicone building blocks",
     "examples": ("Tetramethylsilane", "Trimethylsilanol", "Dimethoxydimethylsilane")},
    # PlastChem's azodyes group also holds benzidines (3,3'-dimethoxy- and 3,3'-dimethylbenzidine, the dyes'
    # precursors): a member carries the azo linkage itself
    {"name": "Azo dyes", "term": "azo dyes", "group": "azodyes", "all": ("azo",),
     "aliases": ("azo dye", "azo colorants", "azo colourants", "azo pigments"),
     "description": "azo dyes and pigments", "examples": ("Sudan I", "Para Red", "Sudan II")},
    # PlastChem's benzothiazole group also holds 1,2-benzisothiazole, an isomer: a member carries the benzothiazole ring
    {"name": "Benzothiazoles", "term": "benzothiazoles", "group": "benzothiazole", "all": ("benzothiazole",),
     "aliases": ("benzothiazole derivatives", "benzothiazole accelerators"),
     "description": "benzothiazole rubber accelerators and their relatives",
     "examples": ("Benzothiazole", "2-Mercaptobenzothiazole", "2-(Methylthio)benzothiazole")},
)
_ELEMENT_NAMES = {"F": "fluorine", "Cl": "chlorine", "Br": "bromine", "I": "iodine", "S": "sulfur", "P": "phosphorus",
                  "Si": "silicon", "B": "boron", "Se": "selenium"}


#: how a family's required structures read ("with a benzophenone core"); a structure not listed reads "a <name> core"
_STRUCTURE_PHRASES = {"azo": "an azo linkage (C-N=N-C)"}


def _family_basis(spec: dict[str, Any]) -> str:
    parts = [f"PlastChem group {spec['group']}"] if "group" in spec else []
    if "or_any" in spec:
        parts[-1] += ", or outside it the structure " + " or ".join(spec["or_any"]).replace("_", " ")
    if "any" in spec:
        parts.append("any of " + ", ".join(spec["any"]).replace("_", " "))
    if "all" in spec:
        parts.append("with " + " and ".join(_STRUCTURE_PHRASES.get(name, f"a {name.replace('_', ' ')} core")
                                            for name in spec["all"]))
    if "none" in spec:
        parts.append("excluding " + ", ".join(spec["none"]).replace("_", " "))
    if "elements" in spec:
        parts.append("containing " + " and ".join(_ELEMENT_NAMES.get(e, e) for e in spec["elements"]))
    if "min_carbons" in spec:
        parts.append(f"at least {spec['min_carbons']} carbons")
    return "; ".join(parts)


def _outside_reason(row: dict[str, Any], mol: Any, held: frozenset[str] = frozenset("CHNO")) -> str:
    """Why a PlastChem entry of a family is not in the release. Since the coverage campaign (A-13, 2026-10-08) computes
    every simulable PlastChem structure, lightest first, a neutral closed-shell molecule built from the elements the
    release holds (`held`) is not computed yet, unless it is above 700 g/mol and too flexible for one conformer."""
    if row["inorganic_compounds"] or row["organometallics"]:
        return "contains a metal"
    if row["UVCBs"] or row["polymers"] or row["mixtures"]:
        return "a mixture or polymer, not one structure"
    if "." in row["smiles"]:
        return "a salt or a mixture of molecules"
    if mol is None:
        return "no structure in PubChem"
    from rdkit import Chem

    if Chem.GetFormalCharge(mol) != 0:
        return "an ion"
    elements = {atom.GetSymbol() for atom in mol.GetAtoms()} - set(held)
    named = sorted(_ELEMENT_NAMES[e] for e in elements if e in _ELEMENT_NAMES)
    if len(named) < len(elements):
        return "contains a metal"
    if named:
        return "contains " + " and ".join(named)
    if any(atom.GetIsotope() for atom in mol.GetAtoms()):
        return "isotope-labelled (excluded by owner decision)"
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return "a radical (open-shell)"
    from rdkit.Chem import Descriptors, rdMolDescriptors

    if Descriptors.MolWt(mol) > 700 and rdMolDescriptors.CalcNumRotatableBonds(mol) > 20:
        return "larger than 700 g/mol and too flexible for one conformer"
    return "not computed yet"


_ENTRY_FLAGS = ("inorganic_compounds", "organometallics", "UVCBs", "polymers", "mixtures")


def _marked(cell: Any) -> bool:
    """Whether a yes/no cell of the workbook says yes."""
    return cell not in (None, 0, "0")


def _workbook_entries(workbook: Path) -> Iterator[tuple[dict[str, Any], str, Any]]:
    """Each PlastChem entry of the workbook: its row by column name, its PlastChem ID, and its molecule (None for a salt,
    a mixture, or no structure RDKit reads)."""
    import openpyxl
    from rdkit import Chem

    sheet = openpyxl.load_workbook(workbook, read_only=True)["Full database"].iter_rows(values_only=True)
    next(sheet)  # section headers
    columns = next(sheet)
    for values in sheet:
        if not values or values[0] is None:
            continue
        row = {name: value for name, value in zip(columns, values) if name}
        row.update({name: _marked(row.get(name)) for name in _ENTRY_FLAGS})
        row["smiles"] = row.get("isomeric_smiles") or row.get("canonical_smiles") or ""
        mol = Chem.MolFromSmiles(row["smiles"]) if row["smiles"] and "." not in row["smiles"] else None
        entry_id = row.get("plastchem_ID")
        entry_id = str(int(entry_id)) if isinstance(entry_id, (int, float)) else str(entry_id or "").split(".")[0]
        yield row, entry_id, mol


def _is_member(spec: dict[str, Any], row: dict[str, Any], structure: Any, patterns: dict[str, Any]) -> bool:
    """Whether an entry belongs to a family. A rule on the structure fails when there is none to look at."""
    def matches(names: Sequence[str]) -> list[bool]:
        return [structure.HasSubstructMatch(patterns[name]) for name in names]

    if "group" in spec and not _marked(row.get(spec["group"])):
        if structure is None or not any(matches(spec.get("or_any", ()))):
            return False
    if not spec.keys() & {"any", "all", "none", "min_carbons", "elements"}:
        return True
    if structure is None:
        return False
    symbols = [atom.GetSymbol() for atom in structure.GetAtoms()]
    return (("any" not in spec or any(matches(spec["any"])))
            and all(matches(spec.get("all", ())))
            and not any(matches(spec.get("none", ())))
            and symbols.count("C") >= spec.get("min_carbons", 0)
            and set(spec.get("elements", ())) <= set(symbols))


def _check_names(spec: dict[str, Any], members: set[int], aliases: dict[str, int], taken: dict[str, str]) -> None:
    """Refuse a family name that a contaminant or another family (`taken`, added to here) already has, and an example
    that is not one of its members."""
    for alias in map(_key, (spec["name"], spec["term"], *spec["aliases"])):
        if alias in aliases:
            raise ValueError(f"family alias {alias!r} of {spec['name']} names a contaminant")
        if taken.setdefault(alias, spec["name"]) != spec["name"]:
            raise ValueError(f"family alias {alias!r} names both {taken[alias]} and {spec['name']}")
    for example in spec["examples"]:
        if aliases.get(_key(example)) not in members:
            raise ValueError(f"{spec['name']} example {example!r} does not resolve to a family member")


def build_families(workbook: str | Path, out: str | Path | None = None, *, asset: str | Path | None = None,
                   specs: Sequence[dict[str, Any]] = _FAMILY_SPECS) -> dict:
    """Write data/plastchem_families.json from the PlastChem workbook: each family's members by InChIKey (the screens
    evaluate those the asset computed) and, for the entries the asset lacks, their names and why. An entry is a member
    through the row that serves it: its own InChIKey, or a row whose plastchem_id lists it (a salt served through its
    neutral parent, A-13), whose structure the patterns are then matched on. Refuses an alias that names a contaminant
    or another family, and an example that does not resolve to one of the family's members."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    workbook, target = Path(workbook), Path(out or _PLASTCHEM_FAMILIES)
    with duckdb.connect(str(asset or _PLASTCHEM_ASSET), read_only=True) as con:
        released = con.execute("SELECT id, inchikey, plastchem_id, smiles FROM contaminants").fetchall()
        aliases = dict(con.execute("SELECT alias, id FROM aliases").fetchall())
        meta = dict(con.execute("SELECT key, value FROM metadata").fetchall())
    held = frozenset((meta.get("elements") or "C,H,N,O").split(","))
    ids = {key: cid for cid, key, _, _ in released}
    smiles_of = {key: smiles for _, key, _, smiles in released}
    by_id: dict[str, str] = {}
    for _, key, pid, _ in released:
        for entry_id in _ids(pid):
            by_id.setdefault(entry_id, key)
    patterns = {name: Chem.MolFromSmarts(smarts) for name, smarts in _SMARTS.items()}
    entries = []
    for row, entry_id, mol in _workbook_entries(workbook):
        own = row.get("inchikey")
        served = own if own in ids else by_id.get(entry_id)
        # an entry served through another row (a salt through its parent) is matched on the structure served
        structure = mol if served in (None, own) or not smiles_of[served] else Chem.MolFromSmiles(smiles_of[served])
        entries.append((row, mol, served, structure))
    taken: dict[str, str] = {}
    families = []
    for spec in specs:
        members, outside = set(), {}
        for row, mol, served, structure in entries:
            if not _is_member(spec, row, structure, patterns):
                continue
            if served:
                members.add(served)
            else:
                name = str(row.get("pubchem_name") or row.get("cas") or row.get("plastchem_ID"))
                outside.setdefault(name, {"name": name, "inchikey": row.get("inchikey") or None,
                                          "reason": _outside_reason(row, mol, held)})
        _check_names(spec, {ids[key] for key in members}, aliases, taken)
        families.append({
            "name": spec["name"], "term": spec["term"], "aliases": list(spec["aliases"]),
            "description": spec["description"], "basis": _family_basis(spec), "examples": list(spec["examples"]),
            "members": sorted(members), "outside_release": sorted(outside.values(), key=lambda item: item["name"]),
        })
    payload = {
        "source": {"workbook": workbook.name, "sha256": hashlib.sha256(workbook.read_bytes()).hexdigest()},
        "checked_against_manifest_sha256": meta.get("manifest_sha256"),
        "families": families,
    }
    target.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    return {family["name"]: len(family["members"]) for family in families}


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--families"]:
        print(json.dumps(build_families(args[1]), indent=2))
        sys.exit(0)
    if args[:1] == ["--temperature"]:
        print(json.dumps(promote_temperature_release(args[1]), indent=2))
        sys.exit(0)
    print(json.dumps(promote_opencosmo_release(
        args[0], allow_preview="--preview" in args,
        extensions=[args[i + 1] for i, arg in enumerate(args) if arg == "--extension"],
    ), indent=2))
