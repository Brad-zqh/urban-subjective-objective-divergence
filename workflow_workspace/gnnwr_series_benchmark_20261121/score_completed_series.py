"""Release all-direction scoring only after every registered model is complete.

This file never selects a hyperparameter, seed, epoch, source dimension or model
from held scores. Missing, malformed or changed runs fail the release gate.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent
P = R.parent / 'geo_reclassified_osd_same_year_20261118_r1'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def metric(y, p):
    e = p - y
    den = ((y - y.mean()) ** 2).sum()
    return dict(n=len(y), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(abs(e))), r2=float(1 - (e ** 2).sum() / den) if den > 0 else None, mean_error=float(e.mean()))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit-only', action='store_true')
    args = ap.parse_args()
    cfg = json.loads((R / 'FROZEN_MATCHED_SERIES.json').read_bytes())
    models = cfg['classical'] + cfg['author_models'] + cfg['mm_models']
    runs = []
    missing = []
    for spec in cfg['case_specs']:
        for model in models:
            folder = R / 'runs' / spec['case'] / model
            done = folder / 'COMPLETE.json'
            if not done.exists():
                missing.append([spec['case'], model])
                continue
            rec = json.loads(done.read_bytes())
            file = folder / 'PREDICTIONS.npz'
            assert sha(file) == rec['prediction_sha256']
            with np.load(file, allow_pickle=False) as a:
                pred = a['predictions']
                assert pred.shape[0] == 3 and np.isfinite(pred).all()
            runs.append((spec, model, folder, rec))
    gate = dict(registered_cases=len(cfg['case_specs']), registered_models=len(models), complete=len(runs), missing=len(missing), missing_runs=missing, outer_targets_opened=False, source_config_sha256=sha(R / 'FROZEN_MATCHED_SERIES.json'))
    (R / 'SCORING_RELEASE_GATE.json').write_text(json.dumps(gate, indent=2), encoding='utf8')
    if args.audit_only:
        print(json.dumps({k: v for (k, v) in gate.items() if k != 'missing_runs'}))
        return
    assert not missing, 'All registered directions/models must finish before held scoring.'
    replay = json.loads((R / 'ALL_CHECKPOINTS_REPLAYED.json').read_bytes())
    assert replay['cases'] == 64 and replay['verified'] == 64 * 33 and (replay['maximum_replay_error_pp'] < 1e-05)
    density = json.loads((R / 'density_support/FROZEN_DENSITY_STRATA.json').read_bytes())
    density_index = {s['case']: s for s in density['records']}
    start = time.perf_counter()
    scores = []
    pred_rows = []
    seed_scores = []
    cost = []
    tuning = []
    stops = []
    profiles = []
    specs_old = json.loads((P / 'FROZEN_DESIGN.json').read_bytes())
    lookup = {s['case']: s for s in specs_old['design_files']}
    for (spec, model, folder, rec) in runs:
        old = lookup[spec['case']]
        n = old['fit_n']
        ids = np.array(old['ids'][n:])
        with np.load(spec['outer'], allow_pickle=False) as a:
            years = a['xyz'][n:, 2].astype(int)
        target = P / 'SCORING_LOCAL_ONLY' / (spec['case'] + '.npy')
        y = np.load(target, allow_pickle=False).astype(float)
        assert y.shape == (len(ids),) and np.isfinite(y).all()
        with np.load(folder / 'PREDICTIONS.npz', allow_pickle=False) as a:
            pred = a['predictions'].astype(float)
        assert pred.shape == (3, len(ids))
        ensemble = pred.mean(0)
        df = R / 'density_support' / (spec['case'] + '.npz')
        assert sha(df) == density_index[spec['case']]['output_sha256']
        with np.load(df, allow_pickle=False) as a:
            strata = a['stratum']
        meta = dict(case=spec['case'], model=model, estimand='three_seed_prediction_mean')
        scores.append(dict(**meta, subset='all', **metric(y, ensemble)))
        for yr in np.unique(years):
            sl = years == yr
            scores.append(dict(**meta, subset=f'year_{yr}', **metric(y[sl], ensemble[sl])))
        for (k, label) in enumerate(['sparse', 'middle', 'dense']):
            sl = strata == k
            scores.append(dict(**meta, subset=label, **metric(y[sl], ensemble[sl])))
        for (i, seed) in enumerate(cfg['seeds']):
            seed_scores.append(dict(case=spec['case'], model=model, seed=seed, **metric(y, pred[i])))
        pred_rows.extend((dict(case=spec['case'], model=model, numeric_row=int(row), year=int(yr), stratum=int(st), observed=float(yy), predicted=float(pp)) for (row, yr, st, yy, pp) in zip(ids, years, strata, y, ensemble)))
        if 'tuning' in rec:
            for (i, t) in enumerate(rec['tuning']):
                tuning.append(dict(case=spec['case'], model=model, recipe=i, **{k: v for (k, v) in t.items() if k not in ['logs', 'recipe']}))
            missing_times = sum((x.get('seconds') is None for x in rec['refits']))
            for (phase, attempts) in [('tuning', rec['tuning']), ('refit', rec['refits'])]:
                for (j, attempt) in enumerate(attempts):
                    detail = attempt.get('numerical_stop') or attempt.get('numerical_failure')
                    if detail:
                        stops.append(dict(case=spec['case'], model=model, phase=phase, attempt=j, detail=json.dumps(detail), actual_checkpoint_epoch=attempt.get('actual_checkpoint_epoch', attempt.get('best_epoch'))))
            cost.append(dict(case=spec['case'], model=model, hot_tuning_seconds=sum((x['seconds'] for x in rec['tuning'])), hot_refit_seconds=None if missing_times else sum((x['seconds'] for x in rec['refits'])), observed_partial_refit_seconds=sum((x.get('seconds') or 0 for x in rec['refits'])), missing_historical_refit_timers=missing_times, end_to_end_seconds=None, peak_allocated_bytes=max((x.get('peak_allocated_bytes') or 0 for x in rec['tuning'] + rec['refits'])), actual_cuda_training_fit_receipts=sum((bool(x.get('all_training_devices_cuda')) for x in rec['tuning'] + rec['refits'])), recovered_historical_refit_checkpoints=sum((bool(x.get('recovered_existing_checkpoint')) for x in rec['refits']))))
        else:
            cost.append(dict(case=spec['case'], model=model, hot_tuning_seconds=None, hot_refit_seconds=None, end_to_end_seconds=rec['seconds'], peak_allocated_bytes=rec['peak_allocated_bytes'], actual_cuda_training_fit_receipts=0, recovered_historical_refit_checkpoints=0))
    out = R / 'scored'
    out.mkdir(exist_ok=True)
    frame = pd.DataFrame(scores)
    frame.to_csv(out / 'scores_by_case_subset.csv', index=False)
    pd.DataFrame(seed_scores).to_csv(out / 'scores_by_case_seed.csv', index=False)
    pd.DataFrame(pred_rows).to_parquet(out / 'held_predictions.parquet', index=False)
    pd.DataFrame(cost).to_csv(out / 'measured_compute.csv', index=False)
    pd.DataFrame(tuning).to_csv(out / 'convergence_audit.csv', index=False)
    pd.DataFrame(stops).to_csv(out / 'numerical_stop_audit.csv', index=False)
    for spec in cfg['case_specs']:
        profiles.extend(json.loads((R / f"CHECKPOINT_REPLAY_{spec['case']}.json").read_bytes())['rows'])
    pd.DataFrame(profiles).to_csv(out / 'independently_measured_inference.csv', index=False)
    all_scores = frame.loc[frame.subset == 'all']
    summary = all_scores.groupby('model').agg(cases=('case', 'size'), mean_rmse=('rmse', 'mean'), median_rmse=('rmse', 'median'), mean_mae=('mae', 'mean'), mean_r2=('r2', 'mean')).reset_index()
    assert (summary.cases == 64).all()
    pivot = all_scores.pivot(index='case', columns='model', values='rmse')
    paired = []
    for model in models:
        delta = pivot[model] - pivot['MM']
        paired.append(dict(model=model, mean_rmse_difference_vs_MM=float(delta.mean()), median_rmse_difference_vs_MM=float(delta.median()), empirical_q25=float(delta.quantile(0.25)), empirical_q75=float(delta.quantile(0.75)), MM_lower=int((delta > 1e-08).sum()), tie=int((abs(delta) <= 1e-08).sum()), MM_higher=int((delta < -1e-08).sum())))
    summary.to_csv(out / 'model_summary.csv', index=False)
    pd.DataFrame(paired).to_csv(out / 'paired_direction_contrasts.csv', index=False)
    report = dict(status='scored', all_cases=64, models=models, proxy_analysis=True, formal=False, estimand='Primary: per-direction RMSE of equal three-seed mean predictions; report all individual seed RMSE separately.', dependence='64 overlapping spatial development directions; empirical IQR and win counts do not imply 64 independent replications.', efficiency_boundary='Classical end-to-end fitting vs neural hot tuning/refit times are separate fields; not a direct speed ratio.', source_config_sha256=sha(R / 'FROZEN_MATCHED_SERIES.json'), script_sha256=sha(__file__), elapsed_seconds=time.perf_counter() - start, finite_checkpoint_policy_sha256=sha(R / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json'), numerical_stops=len(stops), stability_rule='Inner numerical stop restores minimum-inner-RMSE checkpoint. Final numerical stop restores latest finite scheduled checkpoint without held-target selection; actual epochs and all three seeds retained.', manuscript_updated=False, original_VAL_TEST_unchanged=True, measurement_version_changed=False, summary=summary.to_dict('records'), paired=paired)
    (out / 'RESULTS.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
