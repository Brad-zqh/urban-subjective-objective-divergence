"""Extract complete new eight-domain held-direction measurements without Y."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import json, hashlib
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent
RUN = R.parent
G = RUN.parent
OUT = R / 'source_data/measurement'
OUT.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
cfg = json.loads((RUN / 'FROZEN_MATCHED_SERIES.json').read_bytes())
dims = cfg['dimensions']
names = json.loads((RUN / 'FROZEN_MEASUREMENT_PROTOCOL.json').read_bytes())['dimension_names']
blocks = []
pins = {str(RUN / 'FROZEN_MEASUREMENT_PROTOCOL.json'): sha(RUN / 'FROZEN_MEASUREMENT_PROTOCOL.json')}
for spec in cfg['case_specs']:
    p = RUN / 'inputs' / spec['case'] / 'MEASUREMENT_SOURCE.npz'
    pins[str(p)] = sha(p)
    with np.load(p, allow_pickle=False) as a:
        n = int(a['n'])
        ids = a['ids'][n:]
        years = a['years'][n:]
        for (i, (d, name)) in enumerate(zip(dims, names)):
            (o, s, delta, shared, valid) = [a[key][n:, i].copy() for key in ['raw_o', 'raw_s', 'raw_d', 'raw_m', 'pair_valid']]
            np.testing.assert_array_equal(delta[valid], s[valid] - o[valid])
            blocks.append(pd.DataFrame(dict(case=spec['case'], numeric_row=ids, year=years, dimension_code=d, dimension=name, raw_o=o, raw_s=s, raw_d=delta, raw_m=shared, supported=valid)))
raw = pd.concat(blocks, ignore_index=True)
assert len(raw) == 42840 * 8
raw.to_parquet(OUT / 'Paired_Direction_Instances.parquet', index=False)
meta_path = G / 'author_code_alignment_20261122/figures/interpretation/source_data/local_tract_year_long.csv'
meta = pd.read_csv(meta_path, usecols=['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage'], dtype={'tract_geoid_native': 'string'}).drop_duplicates(['numeric_row', 'year'])
assert len(meta) == 8440
u = raw.groupby(['numeric_row', 'year', 'dimension_code', 'dimension'], as_index=False).agg(raw_o=('raw_o', 'median'), raw_s=('raw_s', 'median'), raw_d=('raw_d', 'median'), raw_m=('raw_m', 'median'), supported=('supported', 'any'), direction_instances=('case', 'size'), supported_instances=('supported', 'sum'))
u = u.merge(meta, on=['numeric_row', 'year'], validate='many_to_one')
u.to_csv(OUT / 'Unique_TractYear_Measurements.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
annual = raw[raw.supported].groupby(['dimension_code', 'dimension', 'year']).raw_d.agg(median='median', q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75), n='size').reset_index()
annual.to_csv(OUT / 'Annual_Discrepancy.csv', index=False)
stats = []
for dim in dims:
    q = raw[raw.dimension_code.eq(dim)]
    v = u[u.dimension_code.eq(dim)]
    stats.append(dict(dimension=dim, repeated_paired=int(q.supported.sum()), unique_paired=int(v.supported.sum()), objective_unique=int(v.raw_o.notna().sum()), subjective_unique=int(v.raw_s.notna().sum()), discrepancy_min=float(q.raw_d.min()), discrepancy_max=float(q.raw_d.max())))
pins[str(meta_path)] = sha(meta_path)
summary = dict(status='complete_new8_measurements', raw_rows=len(raw), unique_rows=len(u), dimensions=dims, per_dimension=stats, pins=pins, outer_targets_opened=False)
(OUT / 'MANIFEST.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
print(json.dumps({k: v for (k, v) in summary.items() if k != 'pins'}, indent=2))
