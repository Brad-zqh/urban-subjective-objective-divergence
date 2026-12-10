"""Exact existing maximum-dose common-support comparison on new model arrays."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, time, json, hashlib
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent
BASE = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs'))
roots = {'primary': BASE / 'video8_alignment_20261208', 'global_reference': BASE / 'video8_global_reference_20261208'}
out = roots['primary'] / 'postprocess/planning7/source_data'
while not (out.parent / 'AGGREGATE_COMPLETE.json').exists():
    time.sleep(15)
ranks = pd.read_parquet(roots['primary'] / 'postprocess/aggregate/source_data/fit_year_SES_ranks.parquet')
attrs = ranks.attribute.drop_duplicates().tolist()
names = ['trees', 'depave', 'footways', 'cooling', 'pm25', 'traffic_operations', 'integrated']
parts = []
contrasts = []
indices = [2, 5, 8, 11, 14, 17, 20]
for (model, root) in roots.items():
    complete = json.loads((root / 'postprocess/planning7/COMPLETE.json').read_bytes())
    for receipt in complete['cases']:
        case = receipt['case']
        f = root / 'postprocess/planning7/inference' / case / 'PROJECTIONS.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest() == receipt['output_sha256']
        with np.load(f, allow_pickle=False) as z:
            a = {k: z[k].copy() for k in z.files}
        delta = a['delta'][indices]
        common = a['supported'][indices].all(0)
        assert np.isfinite(delta[:, common]).all()
        key = pd.MultiIndex.from_arrays([a['ids'], a['year']], names=['numeric_row', 'year'])
        rs = ranks[ranks.case.eq(case)]
        lows = rs.pivot(index=['numeric_row', 'year'], columns='attribute', values='q1').reindex(index=key, columns=attrs).fillna(False).to_numpy(bool)
        highs = rs.pivot(index=['numeric_row', 'year'], columns='attribute', values='q4').reindex(index=key, columns=attrs).fillna(False).to_numpy(bool)
        for (i, action) in enumerate(names):
            parts.append(pd.DataFrame(dict(model=model, case=case, numeric_row=a['ids'], year=a['year'], action=action, supported=common, change=np.where(common, delta[i], np.nan))))
            for year in np.unique(a['year']):
                for (j, attr) in enumerate(attrs):
                    low = common & (a['year'] == year) & lows[:, j]
                    high = common & (a['year'] == year) & highs[:, j]
                    n1 = int(low.sum())
                    n4 = int(high.sum())
                    if min(n1, n4) < 10:
                        continue
                    b1 = a['prediction'][low].mean()
                    b4 = a['prediction'][high].mean()
                    c1 = delta[i, low].mean()
                    c4 = delta[i, high].mean()
                    contrasts.append(dict(model=model, case=case, year=int(year), action=action, attribute=attr, n_q1=n1, n_q4=n4, health=(n1 * c1 + n4 * c4) / (n1 + n4), gap=abs(b4 + c4 - b1 - c1) - abs(b4 - b1)))
raw = pd.concat(parts, ignore_index=True)
raw.to_parquet(out / 'Common_Support_All7_Directions.parquet', index=False)
unit = raw.groupby(['model', 'numeric_row', 'year', 'action'], as_index=False).agg(change=('change', 'mean'), supported=('supported', 'any'))
unit.to_parquet(out / 'Common_Support_All7_Unique.parquet', index=False)
summary = unit[unit.supported].groupby(['model', 'action']).agg(n=('change', 'size'), mean_change_pp=('change', 'mean'), median_change_pp=('change', 'median')).reset_index()
assert summary.n.eq(7584).all()
summary.to_csv(out / 'Common_Support_All7_Summary.csv', index=False)
eq = pd.DataFrame(contrasts)
eq.to_csv(out / 'Common_Support_All13_Equity.csv', index=False)
eq.groupby(['model', 'action', 'attribute'], as_index=False).agg(health=('health', 'median'), gap=('gap', 'median'), n=('case', 'size')).to_csv(out / 'Common_Support_All13_Medians.csv', index=False)
(R / 'COMMON_PLANNING_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE', model_count=2, actions=7, common_tract_years=7584, source_data=str(out), new_training=0), indent=2) + '\n', encoding='utf8')
