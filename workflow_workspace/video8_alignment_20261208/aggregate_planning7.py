"""Summarize the new21-target projections under both references."""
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
models = {'primary': BASE / 'video8_alignment_20261208', 'global_reference': BASE / 'video8_global_reference_20261208'}
while not all(((root / 'postprocess/planning7/COMPLETE.json').exists() for root in models.values())):
    time.sleep(15)
original = R.parent / 'environment8_recovered_20261126/postprocess/aggregate/source_data'
ranks = pd.read_parquet(original / 'fit_year_SES_ranks.parquet')
attrs = ranks.attribute.drop_duplicates().tolist()
assert len(attrs) == 13
meta = pd.read_csv(original / 'tract_year_metadata.csv', dtype={'tract_geoid_native': 'string'})
allparts = []
eqrows = []
annual = []
seedrows = []
for (model, root) in models.items():
    folder = root / 'postprocess/planning7'
    complete = json.loads((folder / 'COMPLETE.json').read_bytes())
    proto = json.loads((folder / 'FROZEN_PROTOCOL.json').read_bytes())
    order = proto['actions']
    assert len(order) == 21 and len(complete['cases']) == 64
    for receipt in complete['cases']:
        case = receipt['case']
        file = folder / 'inference' / case / 'PROJECTIONS.npz'
        assert hashlib.sha256(file.read_bytes()).hexdigest() == receipt['output_sha256']
        with np.load(file, allow_pickle=False) as z:
            a = {k: z[k].copy() for k in z.files}
        assert np.allclose(a['delta'], a['seed_delta'].mean(0), atol=0, rtol=0, equal_nan=True)
        key = pd.MultiIndex.from_arrays([a['ids'], a['year']], names=['numeric_row', 'year'])
        rs = ranks[ranks.case.eq(case)]
        low = rs.pivot(index=['numeric_row', 'year'], columns='attribute', values='q1').reindex(index=key, columns=attrs).fillna(False).to_numpy(bool)
        high = rs.pivot(index=['numeric_row', 'year'], columns='attribute', values='q4').reindex(index=key, columns=attrs).fillna(False).to_numpy(bool)
        for (k, s) in enumerate(order):
            delta = a['delta'][k]
            valid = a['supported'][k]
            real = a['realised_dose'][k]
            assert np.array_equal(np.isnan(delta), ~valid)
            allparts.append(pd.DataFrame(dict(model=model, case=case, numeric_row=a['ids'], year=a['year'], action=s['action'], dose=s['dose'], change=delta, supported=valid, realised_dose=real, prediction=a['prediction'])))
            for (j, seed) in enumerate([20261121, 20261122, 20261123]):
                seedrows.append(dict(model=model, case=case, action=s['action'], dose=s['dose'], seed=seed, n=int(valid.sum()), mean_change=float(a['seed_delta'][j, k, valid].mean())))
            for year in np.unique(a['year']):
                good = (a['year'] == year) & valid
                annual.append(dict(model=model, case=case, year=int(year), action=s['action'], dose=s['dose'], n=int(good.sum()), change=float(delta[good].mean()), realised_dose=float(real[good].mean())))
                for (j, attr) in enumerate(attrs):
                    q1 = good & low[:, j]
                    q4 = good & high[:, j]
                    (n1, n4) = (int(q1.sum()), int(q4.sum()))
                    qualified = min(n1, n4) >= 10
                    if qualified:
                        (b1, b4) = (float(a['prediction'][q1].mean()), float(a['prediction'][q4].mean()))
                        (c1, c4) = (float(delta[q1].mean()), float(delta[q4].mean()))
                        hc = (n1 * c1 + n4 * c4) / (n1 + n4)
                        gap = abs(b4 + c4 - b1 - c1) - abs(b4 - b1)
                    else:
                        b1 = b4 = c1 = c4 = hc = gap = np.nan
                    eqrows.append(dict(model=model, case=case, year=int(year), action=s['action'], dose=s['dose'], attribute=attr, n_q1=n1, n_q4=n4, qualified=qualified, q1_change=c1, q4_change=c4, baseline_q1=b1, baseline_q4=b4, health_change=hc, absolute_gap_change=gap))
out = BASE / 'video8_alignment_20261208/postprocess/planning7/source_data'
out.mkdir(exist_ok=True)
raw = pd.concat(allparts, ignore_index=True)
raw.to_parquet(out / 'All_Direction_Projections.parquet', index=False)
eq = pd.DataFrame(eqrows)
eq.to_csv(out / 'All13_Equity.csv', index=False)
pd.DataFrame(annual).to_csv(out / 'Case_Year_Responses.csv', index=False)
pd.DataFrame(seedrows).to_csv(out / 'All_Seed_Responses.csv', index=False)
unit = raw.groupby(['numeric_row', 'year', 'model', 'action', 'dose'], as_index=False).agg(change=('change', 'mean'), prediction=('prediction', 'mean'), supported=('supported', 'any'), realised_dose=('realised_dose', 'mean'), directions=('case', 'size'))
assert unit.groupby(['model', 'action', 'dose']).size().eq(8440).all()
unit.to_parquet(out / 'Unique_TractYear_Projections.parquet', index=False)
meta.to_csv(out / 'TractYear_Metadata.csv', index=False)
summary = unit[unit.supported].groupby(['model', 'action', 'dose'], as_index=False).agg(n=('change', 'size'), mean_change=('change', 'mean'), median_change=('change', 'median'), q25=('change', lambda x: x.quantile(0.25)), q75=('change', lambda x: x.quantile(0.75)))
summary.to_csv(out / 'Action_Dose_Summary.csv', index=False)
eq[eq.qualified].groupby(['model', 'action', 'dose', 'attribute'], as_index=False).agg(health_change=('health_change', 'median'), absolute_gap_change=('absolute_gap_change', 'median')).to_csv(out / 'All13_Median_Health_Equity.csv', index=False)
(out.parent / 'AGGREGATE_COMPLETE.json').write_text(json.dumps(dict(status='COMPLETE', models=list(models), case_count_per_model=64, scenarios_per_model=21, attributes=13, source_data=str(out), health_Y_read=False), indent=2) + '\n', encoding='utf8')
