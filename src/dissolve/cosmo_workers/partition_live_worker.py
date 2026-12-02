"""Live openCOSMO-RS 24a logP(solvent/polymer) for contaminants at any temperature.

Same numerical path as DISSOLVE's temperature release (campaigns/plastchem-hpc/scripts/temperature_worker.py and
temperature_campaign.release): the served contaminant surfaces, the 32 panel-solvent surfaces and the polymer conformer
ensembles (phase8-v1 manifest), phase9_profiles.infinite_dilution at infinite dilution with a pure-component reference,
the Boltzmann-weighted polymer ensemble ("normalized" convention) and the concentration basis:

    logP = (lnγ_polymer,ens - lnγ_solvent)/ln10 + log10(V_polymer,ens / V_solvent)

Run with an interpreter that imports opencosmorspy:
    python live_logp.py --dissolve DISSOLVE_ROOT --out results.json --temperatures 25,100,108 \
        --polymers pe,ps --contaminants ZMWRRFHBXARRRT-UHFFFAOYSA-N,...
"""
import argparse
import csv
import json
import math
import sys
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


def ensemble(rows, activities, temperature):
    """temperature_campaign.ensemble, normalized convention."""
    es = np.array([r['B_energy_hartree'] for r in rows]); de = es - es.min()
    norm = -de * 2625.4996394799 / (.00831446261815324 * temperature); norm -= logsumexp(norm)
    vols = np.array([r['B_cavity_cm3_mol'] for r in rows])
    vals = np.array(activities)
    return -float(logsumexp(norm - vals)), float(np.exp(norm) @ vols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dissolve', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--temperatures', required=True, help='°C, comma separated')
    ap.add_argument('--polymers', required=True)
    ap.add_argument('--contaminants', required=True, help='InChIKeys, comma separated')
    args = ap.parse_args()
    root = args.dissolve.resolve()
    hpc = root / 'campaigns/plastchem-hpc'
    sys.path.insert(0, str(hpc / 'scripts'))
    from phase9_profiles import ProfileCache, infinite_dilution

    surf = hpc / 'opencosmo-outputs/opencosmo-outputs'
    rows = list(csv.DictReader(open(surf / 'MANIFEST.tsv'), delimiter='\t'))
    by_sha = {r['sha256']: surf / r['path'] for r in rows}
    by_key = {r['identity']: r for r in rows if r['category'] == 'contaminant'}
    manifest = json.loads((hpc / 'calculation-files/phase8-v1/manifest.json').read_text())

    def sha_of(staged):
        return staged.split('/')[-1].split('.')[0]

    cache = ProfileCache()
    keys = args.contaminants.split(',')
    solutes = [cache.get(surf / by_key[k]['path'], by_key[k]['sha256']) for k in keys]
    solvents = manifest['solvents']
    polymers = {p: manifest['polymers'][p] for p in args.polymers.split(',')}
    temps_c = [float(t) for t in args.temperatures.split(',')]
    out = dict(method='openCOSMO-RS 24a, infinite dilution, pure-component reference; normalized polymer ensemble; '
                      'concentration basis; same surfaces and ensembles as the DISSOLVE temperature release',
               contaminants={k: by_key[k]['name'] for k in keys}, results=[], timing_s={})
    for t_c in temps_c:
        t_k = float(Decimal('273.15') + Decimal(str(t_c)))
        t0 = time.monotonic()
        lng_s = {}
        for s in solvents:
            ph = cache.get(by_sha[sha_of(s['B'])], sha_of(s['B']))
            lng_s[s['name']] = infinite_dilution(solutes, ph, temperature=t_k)
        for pname, confs in polymers.items():
            per_conf = []
            for c in confs:
                ph = cache.get(by_sha[sha_of(c['B'])], sha_of(c['B']))
                per_conf.append(infinite_dilution(solutes, ph, temperature=t_k))
            per_conf = np.array(per_conf)                       # conformers x solutes
            for i, k in enumerate(keys):
                gp, vp = ensemble(confs, per_conf[:, i], t_k)
                for s in solvents:
                    logp = (gp - lng_s[s['name']][i]) / math.log(10) + math.log10(vp / s['B_volume'])
                    out['results'].append(dict(inchikey=k, contaminant=by_key[k]['name'], polymer=pname,
                                               solvent=s['name'], temperature_c=t_c, logp=logp))
        out['timing_s'][str(t_c)] = round(time.monotonic() - t0, 2)
        print(json.dumps(dict(temperature_c=t_c, seconds=out['timing_s'][str(t_c)])), flush=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
