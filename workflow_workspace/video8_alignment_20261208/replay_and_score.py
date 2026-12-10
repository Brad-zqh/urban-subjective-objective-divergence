"""Cold-replay sealed model states before evaluating any outer outcomes."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, sys, json, time, hashlib, gc
import numpy as np, pandas as pd, torch
import run_video8 as v
import run_matched_video8 as matched
R = v.R
w = v.w
stable = v.stable

def metric(y, p):
    err = p - y
    den = ((y - y.mean()) ** 2).sum()
    return dict(n=len(y), rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(abs(err))), bias=float(err.mean()), r2=float(1 - (err ** 2).sum() / den) if den > 0 else None)

def replay(out, config_path, kind):
    c = json.loads(config_path.read_bytes())
    names = c['classical'] + c['author_models'] + c['mm_models']
    assert (out / 'TRAINING_COMPLETE.json').exists()
    if kind == 'matched':
        w.load = matched.load
        w.make_model = matched.make_model
        w.MM_MODELS = matched.MM
        load = matched.load
    else:
        w.load = v.load
        w.make_model = v.make_model
        w.MM_MODELS = v.ARMS
        load = v.load
    w.R = out
    source = w.author.authors()
    mm = w.old.original_worker()
    proof = []
    for s in c['case_specs']:
        data = load(s, 'outer')
        data['case'] = s['case']
        data['input_sha256'] = s['outer_sha256']
        for name in names:
            folder = out / 'runs' / s['case'] / name
            rec = json.loads((folder / 'COMPLETE.json').read_bytes())
            predfile = folder / 'PREDICTIONS.npz'
            assert v.sha(predfile) == rec['prediction_sha256']
            saved = np.load(predfile, allow_pickle=False)['predictions']
            replays = []
            if name in c['classical']:
                choice = json.loads((folder / 'SEALED_SELECTION.json').read_bytes())['selection']
                (yp, _) = w.classical(data, name, choice)
                err = float(abs(yp - saved[0]).max())
                assert err < 0.0001
                replays.append(dict(deterministic=True, max_pp=err))
            else:
                choice = json.loads((folder / 'SEALED_SELECTION.json').read_bytes())
                for (j, seed) in enumerate(c['seeds']):
                    cp = folder / f'CHECKPOINT_{seed}.pt'
                    (rr, yp, beta) = stable.replay_existing(data, name, choice, cp, source, mm)
                    err = float(abs(yp - saved[j]).max())
                    assert err < 0.0001
                    replays.append(dict(seed=seed, max_pp=err, checkpoint_sha256=v.sha(cp)))
            proof.append(dict(case=s['case'], model=name, prediction_sha256=v.sha(predfile), replays=replays))
        v.save(out / 'REPLAY_PROGRESS.json', dict(last_case=s['case'], records=len(proof), outer_outcomes_opened=False))
        del data
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(status='ALL_PREDICTIONS_COLD_REPLAYED_BEFORE_SCORING', model_directions=len(proof), records=proof, maximum_replay_error_pp=max((x['max_pp'] for r in proof for x in r['replays'])), outer_outcomes_opened=False, config_sha256=v.sha(config_path))
    v.save(out / 'PREDICTION_MANIFEST.json', result)
    return c

def score(out, c):
    seal = out / 'PREDICTION_MANIFEST.json'
    assert json.loads(seal.read_bytes())['outer_outcomes_opened'] is False
    targetfile = v.BASE / 'benchmark/scored/held_predictions.parquet'
    target = pd.read_parquet(targetfile, columns=['case', 'numeric_row', 'year', 'observed']).drop_duplicates()
    assert len(target) == 42840
    names = c['classical'] + c['author_models'] + c['mm_models']
    scores = []
    seeds = []
    predictions = []
    for s in c['case_specs']:
        with np.load(v.BASE / 'inputs' / s['case'] / 'MEASUREMENT_SOURCE.npz', allow_pickle=False) as a:
            ids = a['ids']
            n = int(a['n'])
            years = a['years']
        meta = pd.DataFrame(dict(case=s['case'], numeric_row=ids[n:], year=years[n:])).merge(target, on=['case', 'numeric_row', 'year'], how='left', validate='one_to_one')
        assert meta.observed.notna().all()
        y = meta.observed.to_numpy()
        for name in names:
            a = np.load(out / 'runs' / s['case'] / name / 'PREDICTIONS.npz', allow_pickle=False)['predictions']
            assert a.shape == (3, len(y))
            for (j, seed) in enumerate(c['seeds']):
                seeds.append(dict(case=s['case'], model=name, seed=seed, **metric(y, a[j])))
            p = a.mean(0)
            scores.append(dict(case=s['case'], model=name, **metric(y, p)))
            frame = meta.copy()
            frame['model'] = name
            frame['predicted'] = p
            predictions.append(frame)
    folder = out / 'scored'
    folder.mkdir(exist_ok=True)
    d = pd.DataFrame(scores)
    d.to_csv(folder / 'scores_by_case.csv', index=False)
    pd.DataFrame(seeds).to_csv(folder / 'scores_by_case_seed.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(folder / 'held_predictions.parquet', index=False)
    summary = d.groupby('model').agg(directions=('case', 'nunique'), mean_rmse=('rmse', 'mean'), median_rmse=('rmse', 'median'), std_rmse=('rmse', 'std'), mean_mae=('mae', 'mean'), mean_r2=('r2', 'mean'), mean_bias=('bias', 'mean')).sort_values('mean_rmse')
    summary.to_csv(folder / 'model_summary.csv')
    primary = 'MM' if 'MM' in names else 'MM_VIDEO8'
    wide = d.pivot(index='case', columns='model', values='rmse')
    contrasts = []
    for name in names:
        if name == primary:
            continue
        vdiff = wide[name] - wide[primary]
        contrasts.append(dict(primary=primary, comparison=name, mean_RMSE_gain_pp=float(vdiff.mean()), median_gain_pp=float(vdiff.median()), q25=float(vdiff.quantile(0.25)), q75=float(vdiff.quantile(0.75)), primary_better=int((vdiff > 0).sum()), equal=int((vdiff == 0).sum()), primary_worse=int((vdiff < 0).sum())))
    pd.DataFrame(contrasts).to_csv(folder / 'paired_RMSE_contrasts.csv', index=False)
    v.save(folder / 'RESULTS.json', dict(status='SCORED_AFTER_COMPLETE_COLD_REPLAY', directions=64, models=len(names), repeated_held_assessments_per_model=42840, unique_tract_years_per_model=8440, primary=primary, prediction_manifest_sha256=v.sha(seal), target_source_sha256=v.sha(targetfile), best_mean_RMSE_model=summary.index[0], model_summary=summary.reset_index().to_dict('records'), contrasts=contrasts, proxy_analysis=True, formal=False, old_results_replaced=False))
    print(json.dumps(dict(status='SCORED', stage=out.name, best_mean_RMSE=summary.index[0], model_count=len(names))), flush=True)

def main():
    tasks = [(v.OUT, v.OUT / 'FROZEN_MATCHED_VIDEO8.json', 'four'), (matched.OUT, matched.OUT / 'FROZEN_MATCHED_VIDEO8_15.json', 'matched')]
    while not all(((out / 'TRAINING_COMPLETE.json').exists() for (out, _, _) in tasks)):
        if any(((out / 'FAILED.json').exists() for (out, _, _) in tasks)):
            raise RuntimeError('Owned training stage failed; scoring remains sealed')
        time.sleep(20)
    assert torch.cuda.is_available()
    runtime = w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.25)
    v.recovered.configure()
    for (out, config, kind) in tasks:
        c = replay(out, config, kind)
        score(out, c)
    v.save(R / 'EXPERIMENTS_COMPLETE.json', dict(status='COMPLETE_both_stages_cold_replayed_and_scored', four_arm=str(v.OUT / 'scored/RESULTS.json'), matched15=str(matched.OUT / 'scored/RESULTS.json'), old_results_replaced=False))
if __name__ == '__main__':
    main()
