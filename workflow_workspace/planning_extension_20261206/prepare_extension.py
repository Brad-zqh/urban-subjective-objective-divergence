"""Outcome-blind raw-unit planning targets; saved model and original scenarios stay fixed."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import ast, json, hashlib
import numpy as np, pandas as pd
O = Path(__file__).resolve().parent
G = O.parent
R = G / 'environment8_recovered_20261126'
CORE = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/tmp/numeric_input_v208_proxy_gsv_os/core_inputs.npz'))
PARENT = R / 'postprocess/planning'
EXT = G / 'journal_quality_revision_20261124/environment_extension/OBJECTIVE_RECOVERY_CANDIDATES_V1.csv'
TRAFFIC = G / 'dimension_recovery_20261126/TRAFFIC_REGION_NATIVE_TRACT_YEAR.csv'
P = G / 'geo_reclassified_osd_same_year_20261118_r1/prepare_same_year.py'
OS = Path(_release_path('RUNTIME_ROOT', 'run_geo_citywalk_video_osd_20261113.py'))
D8 = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ1_measurement/D8_EPA_IDW_TRACT_YEAR_COMPONENTS_V2.csv'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
cfg = json.loads((R / 'FROZEN_MATCHED_SERIES.json').read_bytes())
dims = cfg['dimensions']
actions = [dict(id='cooling', name='Surface-cooling retrofit target', dimensions=['D7'], fields=['d7_lst_summer_mean_c', 'd7_lst_summer_p90_c'], doses=[0.5, 1.0, 2.0], dose_unit='degrees C reduction in summer surface-temperature mean and p90', interpretation='Conditional attainment of a cooling target; no conversion to roof area, shade coverage, air temperature or a specific construction effect.'), dict(id='pm25', name='Fine-particle pollution-control target', dimensions=['D8'], fields=['d8_obj_pm25_idw_concentration'], doses=[0.05, 0.1, 0.2], dose_unit='fractional reduction in annual PM2.5 concentration', interpretation='Pollution-control performance target; NO2 and O3 held fixed; no claim that a specific emissions measure guarantees this concentration reduction.'), dict(id='traffic_operations', name='Traffic-flow operations target', dimensions=['D10'], fields=['inverse_speed'], doses=[0.05, 0.1, 0.2], dose_unit='fractional increase in regional mean speed', interpretation='Regional congestion/flow target; not traffic-volume reduction, traffic calming, emissions reduction or improved safety.'), dict(id='integrated', name='Integrated walkability, cooling and clean-air renewal', dimensions=['D3', 'D7', 'D8'], fields=['d3_obj_walkable_edge_density_km_per_km2', 'd7_lst_summer_mean_c', 'd7_lst_summer_p90_c', 'd8_obj_pm25_idw_concentration'], doses=[1, 2, 3], dose_unit='low/medium/high package; mean fraction of three targets attained', components=dict(footway_km_per_km2=[0.1, 0.25, 0.5], surface_cooling_C=[0.5, 1.0, 2.0], PM25_reduction_fraction=[0.05, 0.1, 0.2]), interpretation='Joint attainment of three specified targets, not an equal-cost alternative or a budget-optimal design.')]
protocol = dict(version='planning_extension_20261206_P2r1', registered_UTC=datetime.now(timezone.utc).isoformat(), status='registered_before_scenario_predictions', scientific_question='Can non-greening and integrated planning targets lower projected mental-health burden and community disparities?', actions=actions, cases=64, seeds=cfg['seeds'], model='Adopted frozen local-ridge eight-domain MM; no fitting, tuning or checkpoint selection', model_protocol_sha256=sha(R / 'FROZEN_MATCHED_SERIES.json'), baseline_replay_tolerance_pp=1e-05, new_training=0, held_outcome_access=False, original_VAL_TEST_unchanged=True, proxy_analysis=True, formal=False, support='Observed changed raw endpoints; all affected O/S pairs and numeric M/D columns active. Preserve all held rows, unsupported responses NA, supported zero intensity retained.', intensity_caps='Fitting-year p5 lower bounds for adverse heat and PM2.5; fitting-year p95 upper bounds for footways and regional mean speed. Zero feasible change stays zero.', transforms='Existing fitting-year component ECDF and dimension averaging unchanged. Recompute O, M and D only for held rows. Hold S, multimodal context, controls, relation graphs, fitted coefficients and factual anchors fixed.', equity='All13 original attributes; original fitting-year quartiles and n>=10 within supported Q1/Q4; evaluate mean burden change and absolute community-gap change.', uncertainty='All64 overlapping geographic directions and3seeds retained; descriptive direction/seed variation, no independent-fold CI or causal effect.', comparison='Twelve new action-dose targets; original9 scenarios kept intact; no selection by desired benefit. Targets are in different units and have no equal-cost ranking.', runtime='A800 registered-origin TCP timed out on fresh check. Saved-checkpoint inference may use local CUDA, one process/CPU1/allocator ceiling10percent/approximately1.6GiB; exact factual replay must pass. No CPU inference fallback.', source_sha256={str(p): sha(p) for p in [CORE, EXT, TRAFFIC, P, OS, D8, Path(__file__), R / 'FROZEN_MEASUREMENT_PROTOCOL.json', PARENT / 'FROZEN_PROTOCOL.json', PARENT / 'INPUTS_COMPLETE.json']})
pf = O / 'FROZEN_PROTOCOL.json'
if pf.exists():
    old = json.loads(pf.read_bytes())
    protocol['registered_UTC'] = old['registered_UTC']
    if old != protocol:
        assert not (O / 'INFERENCE_ENTRY.json').exists() and (not (O / 'inference').exists())
        correction = O / 'PREPARATION_CORRECTION.json'
        if not correction.exists():
            write(correction, dict(previous_protocol=old, correction='Pre-inference unit assertion corrected to actual source PM25/ug_m3; exact immutable parent footway transform reused in package.', predictions_at_correction=0))
        write(pf, protocol)
else:
    write(pf, protocol)
units = pd.read_csv(D8, usecols=['pollutant', 'unit']).drop_duplicates()
assert units[units.pollutant.eq('PM25')]['unit'].tolist() == ['ug_m3'], units.to_dict('records')
env = dict(np=np, pd=pd)
for (path, names) in [(OS, ['midrank', 'masked_mean']), (P, ['year_rank'])]:
    tree = ast.parse(path.read_text(encoding='utf8'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), env)
    env['osd'] = SimpleNamespace(midrank=env['midrank'], masked_mean=env['masked_mean'])
rank = env['year_rank']
mean = env['masked_mean']
with np.load(CORE, allow_pickle=False) as z:
    physical = np.where(z['current_available'], z['current'], np.nan)
    columns = z['features'].tolist()
    dtype = z['current'].dtype
physical8 = pd.read_csv(EXT).sort_values('numeric_row')
traffic = pd.read_csv(TRAFFIC).sort_values('numeric_row')
heat = physical8[['d7_lst_summer_mean_c', 'd7_lst_summer_p90_c']].to_numpy().astype(dtype)
heat[~physical8.d7_s2_moderate.to_numpy(bool)] = np.nan
inv = traffic.inverse_speed.where(traffic.engineering_eligible).to_numpy().astype(dtype)
pmcols = [columns.index('d8_obj_' + p + '_idw_concentration') for p in ['no2', 'o3', 'pm25']]
walkcol = columns.index('d3_obj_walkable_edge_density_km_per_km2')
scenarios = [dict(action=a['id'], dose=dose, unit=a['dose_unit']) for a in actions for dose in a['doses']]
records = []
parent = json.loads((PARENT / 'INPUTS_COMPLETE.json').read_bytes())
parents = {r['case']: r for r in parent['cases']}
footway_indices = [i for (i, s) in enumerate(parent['scenario_order']) if s['action'] == 'footways']
assert len(footway_indices) == 3
for spec in cfg['case_specs']:
    case = spec['case']
    folder = O / 'inputs' / case
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(R / 'inputs' / case / 'MEASUREMENT_SOURCE.npz', allow_pickle=False) as z:
        r = {k: z[k].copy() for k in z.files}
    with np.load(R / 'inputs' / case / 'MODEL_DESIGN.npz', allow_pickle=False) as z:
        x = z['x']
        n = int(z['n'])
    meta = json.loads((R / 'inputs' / case / 'COMPLETE.json').read_bytes())
    start = meta['control_prefix']
    active = x[:n, start:start + 16].std(0).reshape(2, 8) > 1e-08
    pp = PARENT / parents[case]['path']
    assert sha(pp) == parents[case]['sha256']
    with np.load(pp, allow_pickle=False) as z:
        foot = {k: z[k].copy() for k in ['new_o', 'supported', 'realised_dose', 'baseline_o']}
    assert np.allclose(foot['baseline_o'], r['raw_o'][n:], atol=1e-07, rtol=0, equal_nan=True)
    ids = r['ids']
    yrs = r['years']
    hold = ids[n:]
    yy = yrs[n:]
    h = heat[ids]
    a = physical[ids][:, pmcols]
    v = inv[ids]

    def ranks(hh, aa, vv, ww):
        result = r['raw_o'].copy()
        result[:, 5] = mean(np.column_stack([rank(hh[:, j], yrs, n) for j in range(2)]))
        result[:, 6] = mean(np.column_stack([rank(aa[:, j], yrs, n) for j in range(3)]))
        result[:, 7] = rank(vv, yrs, n)
        if ww is not None:
            base = physical[ids, walkcol]
            oldrank = rank(-base, yrs, n)
            newrank = rank(-ww, yrs, n)
            raise AssertionError('Integrated D3 must reuse the exact existing certified parent footway transform.')
        return result
    baseline = ranks(h, a, v, None)
    err = float(np.nanmax(abs(baseline - r['raw_o'])))
    assert np.allclose(baseline, r['raw_o'], rtol=0, atol=1e-07, equal_nan=True), (case, err)
    new = []
    support = []
    realised = []
    details = []
    for scenario in scenarios:
        action = next((a for a in actions if a['id'] == scenario['action']))
        level = action['doses'].index(scenario['dose'])
        cool = action['id'] in ['cooling', 'integrated']
        clean = action['id'] in ['pm25', 'integrated']
        flow = action['id'] == 'traffic_operations'
        walk = action['id'] == 'integrated'
        hh = h.copy()
        aa = a.copy()
        vv = v.copy()
        ww = physical[ids, walkcol].copy() if walk else None
        obs = np.ones(len(hold), bool)
        att = np.zeros((len(hold), 4))
        if cool:
            obs &= np.isfinite(h[n:]).all(1)
        if clean:
            obs &= np.isfinite(a[n:, 2])
        if flow:
            obs &= np.isfinite(v[n:]) & (v[n:] > 0)
        if walk:
            obs &= np.isfinite(ww[n:]) & foot['supported'][footway_indices[level]]
        for year in np.unique(yy):
            take = (yy == year) & obs
            query = np.flatnonzero(take) + n
            fit = yrs[:n] == year
            if not len(query):
                continue
            if cool:
                bounds = [np.quantile(h[:n, j][fit & np.isfinite(h[:n, j])], 0.05) for j in range(2)]
                delta = np.maximum(0, np.minimum([0.5, 1, 2][level], np.minimum(h[query, 0] - bounds[0], h[query, 1] - bounds[1])))
                hh[query] -= delta[:, None]
                att[take, 0] = delta
            if clean:
                ref = a[:n, 2][fit & np.isfinite(a[:n, 2])]
                delta = np.maximum(0, np.minimum(a[query, 2] * [0.05, 0.1, 0.2][level], a[query, 2] - np.quantile(ref, 0.05)))
                aa[query, 2] -= delta
                att[take, 1] = delta
            if flow:
                speed = 1 / v[query]
                ref = 1 / v[:n][fit & np.isfinite(v[:n]) & (v[:n] > 0)]
                delta = np.maximum(0, np.minimum(speed * [0.05, 0.1, 0.2][level], np.quantile(ref, 0.95) - speed))
                vv[query] = 1 / (speed + delta)
                att[take, 2] = delta / speed
        updated = ranks(hh, aa, vv, None)
        if walk:
            updated[n:, 2] = foot['new_o'][footway_indices[level], :, 2]
            att[:, 3] = foot['realised_dose'][footway_indices[level]]
        affected = [dims.index(d) for d in action['dimensions']]
        valid = obs & r['pair_valid'][n:, affected].all(1) & active[:, affected].all()
        assert np.allclose(updated[:n], baseline[:n], rtol=0, atol=0, equal_nan=True)
        if not walk:
            assert np.allclose(updated[:, 2], r['raw_o'][:, 2], atol=0, rtol=0, equal_nan=True)
        for j in range(8):
            if j not in affected:
                assert np.allclose(updated[:, j], baseline[:, j], rtol=0, atol=0, equal_nan=True), (case, j)
        amount = att[:, 0] if cool and (not walk) else att[:, 1] if clean and (not walk) else att[:, 2] if flow else np.mean(np.column_stack([att[:, 0] / [0.5, 1, 2][level], np.divide(att[:, 1], a[n:, 2] * [0.05, 0.1, 0.2][level], out=np.zeros(len(hold)), where=a[n:, 2] > 0), att[:, 3] / [0.1, 0.25, 0.5][level]]), 1)
        new.append(updated[n:])
        support.append(valid)
        realised.append(amount)
        details.append(att)
    file = folder / 'ACTION_INPUTS.npz'
    np.savez_compressed(file, ids=hold, year=yy, new_o=np.array(new), supported=np.array(support), realised_dose=np.array(realised), component_realised=np.array(details), baseline_o=r['raw_o'][n:])
    records.append(dict(case=case, path=file.relative_to(O).as_posix(), sha256=sha(file), baseline_O_reconstruction_max_error=err, supported=np.array(support).sum(1).tolist()))
write(O / 'INPUTS_COMPLETE.json', dict(status='prepared', cases=records, scenario_order=scenarios, protocol_sha256=sha(pf), health_outcomes_opened=False))
print(json.dumps(dict(status='PREPARED_NO_PREDICTIONS', cases=64, scenarios=len(scenarios), max_baseline_error=max((r['baseline_O_reconstruction_max_error'] for r in records)))))
