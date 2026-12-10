"""Seal192 global-reference checkpoint replays, then score with frozen outcomes."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, time, json, gc
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np, pandas as pd, torch
import run_video8 as v
import run_global_video8 as g

def main():
    while not (g.OUT / 'TRAINING_COMPLETE.json').exists():
        if (g.OUT / 'FAILED.json').exists():
            raise RuntimeError('Global worker failed')
        time.sleep(15)
    v.w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.08)
    scope = g.operators()
    cfg = g.configuration()
    v.w.make_model = scope['make_model']
    records = []
    for spec in cfg['case_specs']:
        scope['load'](spec, 'inner')
        data = scope['load'](spec, 'outer')
        data.update(case=spec['case'], input_sha256=spec['outer_sha256'])
        folder = g.OUT / 'runs' / spec['case'] / 'MM'
        rec = json.loads((folder / 'COMPLETE.json').read_bytes())
        assert v.sha(folder / 'PREDICTIONS.npz') == rec['prediction_sha256']
        saved = np.load(folder / 'PREDICTIONS.npz', allow_pickle=False)['predictions']
        selection = json.loads((folder / 'SEALED_SELECTION.json').read_bytes())
        proof = []
        for (j, seed) in enumerate(cfg['seeds']):
            cp = folder / f'CHECKPOINT_{seed}.pt'
            assert v.sha(cp) == rec['refits'][j]['checkpoint_sha256']
            (receipt, p, beta) = v.stable.replay_existing(data, 'MM', selection, cp, {}, scope['mm'])
            error = float(abs(p - saved[j]).max())
            assert error < 1e-05
            proof.append(dict(seed=seed, replay_max_pp=error, checkpoint_sha256=v.sha(cp)))
        records.append(dict(case=spec['case'], replays=proof))
        del data
        gc.collect()
        torch.cuda.empty_cache()
    v.save(g.OUT / 'PREDICTION_MANIFEST.json', dict(status='ALL192_COLD_REPLAYED_BEFORE_GLOBAL_SCORING', cases=records, outer_health_targets_opened=False))
    matched = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_matched15_20261208/scored'))
    while not (matched / 'RESULTS.json').exists():
        time.sleep(15)
    target = pd.read_parquet(matched / 'held_predictions.parquet')
    target = target[target.model.eq('MM')][['case', 'numeric_row', 'year', 'observed']].copy()
    assert len(target) == 42840
    scores = []
    predictions = []
    for spec in cfg['case_specs']:
        folder = g.OUT / 'runs' / spec['case'] / 'MM'
        a = np.load(folder / 'PREDICTIONS.npz', allow_pickle=False)['predictions']
        group = target[target.case.eq(spec['case'])].copy()
        assert len(group) == a.shape[1]
        p = a.mean(0)
        y = group.observed.to_numpy()
        err = p - y
        scores.append(dict(case=spec['case'], model='MM_global_video8', n=len(y), rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(abs(err))), r2=float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()), mean_error=float(err.mean())))
        group['model'] = 'MM_global_video8'
        group['predicted'] = p
        predictions.append(group)
        state = torch.load(folder / f"CHECKPOINT_{cfg['seeds'][0]}.pt", map_location='cpu', weights_only=True)['state_dict']
        scope['load'](spec, 'inner')
        data = scope['load'](spec, 'outer')
        reference = (data['full_x'][data['n']:].double() @ state['global_reference_beta'].to('cuda').double()).cpu().numpy()
        ridge = np.load(matched.parent / 'runs' / spec['case'] / 'Ridge/PREDICTIONS.npz', allow_pickle=False)['predictions'][0]
        error = float(abs(reference - ridge).max())
        assert error < 0.0001
        records[[r['case'] for r in records].index(spec['case'])]['matched_Ridge_reference_max_error_pp'] = error
    out = g.OUT / 'scored'
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(scores)
    df.to_csv(out / 'scores_by_case.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(out / 'held_predictions.parquet', index=False)
    summary = {k: float(df[k].mean()) for k in ['rmse', 'mae', 'r2', 'mean_error']}
    v.save(out / 'RESULTS.json', dict(status='SCORED_after192_cold_replays', directions=64, held_instances=42840, model='MM_global_video8', mean_metrics=summary, records=records, reference_selection_inner_only=True, primary_local_model_retained=True, new_independent_test=False))
    print(json.dumps(summary), flush=True)
if __name__ == '__main__':
    main()
