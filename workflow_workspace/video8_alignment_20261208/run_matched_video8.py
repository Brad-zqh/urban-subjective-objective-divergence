"""Matched15-method video8 continuation; waits for owned four-arm experiment."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, sys, json, hashlib, shutil, time, gc
import numpy as np, torch
import run_video8 as v
R = v.R
OUT = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_matched15_20261208'))
w = v.w
stable = v.stable
MM = ['MM', 'MM_no_GTGNN', 'MM_no_GTNNWR', 'MM_no_D', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill']

def config():
    c = v.cfg()
    parent = json.loads((v.BASE / 'FROZEN_MATCHED_SERIES.json').read_bytes())
    c.update(classical=parent['classical'], author_models=parent['author_models'], mm_models=MM, output=str(OUT), worker_sha256=v.sha(__file__), video8_input_policy='All15methods receive the same x,5source contexts and18video8 columns; same standardisation,inner tuning,epoch cap,seeds and target.', MM_reuse='Four-arm MM_VIDEO8 states may be reused as identical MM architecture after per-seed prediction equality; baseline fitting/code unchanged.', registration='Declared before opening any new outer outcomes; no selection based on stage1 outer scores.')
    return c

def load(spec, which):
    data = v.load(spec, which)
    av = data['video8'].cpu().numpy()
    context = data['context'].cpu().numpy()
    x = data['native_x'].cpu().numpy()
    n = data['n']
    extra = np.c_[context.reshape(len(x), -1), av]
    mu = extra[:n].mean(0)
    sd = extra[:n].std(0)
    extra = (extra - mu) / np.where(sd > 1e-08, sd, 1)
    extra[:, sd <= 1e-08] = 0
    full = np.c_[x, extra].astype('float32')
    beta = np.linalg.lstsq(full[:n].astype(float), data['y_fit'].cpu().numpy().astype(float) / 10, rcond=1e-08)[0]
    data.update(full_x=torch.as_tensor(full, device='cuda'), beta=torch.as_tensor(beta, device='cuda', dtype=torch.float32), extra_mean=mu, extra_sd=sd, video_auxiliary=data['video8'])
    return data

def make_model(data, name, recipe, source, mm):
    return v.recovered.make_model(data, name, recipe, source, mm)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = config()
    v.save(OUT / 'FROZEN_MATCHED_VIDEO8_15.json', c)
    while not (v.OUT / 'TRAINING_COMPLETE.json').exists():
        if (v.OUT / 'FAILED.json').exists():
            raise RuntimeError('Owned four-arm stage failed; stop continuation')
        time.sleep(20)
    runtime = w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.25)
    v.recovered.OUT = OUT
    v.recovered.MEAS = v.BASE / 'inputs'
    v.recovered.configure()
    w.R = OUT
    w.load = load
    w.make_model = make_model
    w.MM_MODELS = MM
    w.SEEDS = [20261121, 20261122, 20261123]
    source = w.author.authors()
    mm = w.old.original_worker()
    runtime.update(actual_allocator_fraction=0.25, local_GPU_fallback=True, CPU_fallback=False, PID=os.getpid(), worker_sha256=v.sha(__file__))
    shutil.copyfile(v.BASE / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json', OUT / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json')
    v.save(OUT / 'CUDA_RUNTIME.json', runtime)
    data = load(c['case_specs'][0], 'inner')
    admission = []
    for name in c['author_models'] + MM:
        recipe = (c['author_recipes'] if name in c['author_models'] else c['mm_recipes'])[0]
        (rec, yp, beta, state) = stable.train(data, name, recipe, 8, source, mm, c['seeds'][0], False)
        assert rec['all_training_devices_cuda']
        (model, opt, predict) = make_model(data, name, recipe, source, mm)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            again = np.concatenate([predict(slice(j, j + 256))[0].cpu().numpy() for j in range(data['n'], len(data['full_x']), 256)])
        err = float(abs(again - yp).max())
        assert err < 0.0001
        admission.append(dict(model=name, replay_max_pp=err, seconds=rec['seconds'], peak_allocated_bytes=rec['peak_allocated_bytes']))
        del model, opt, predict, state
        gc.collect()
        torch.cuda.empty_cache()
    v.save(OUT / 'CUDA_ADMISSION.json', dict(status='PASS_all11neural_models_real_CUDA_and_replay', records=admission, worker_sha256=v.sha(__file__), outer_outcomes_opened=False))
    lock = OUT / 'RUN.lock'
    with lock.open('x') as f:
        f.write(json.dumps(dict(pid=os.getpid(), worker_sha256=v.sha(__file__), created=time.time())))
    start = time.perf_counter()
    try:
        for spec in c['case_specs']:
            dest = OUT / 'runs' / spec['case'] / 'MM'
            src = v.OUT / 'runs' / spec['case'] / 'MM_VIDEO8'
            if not (dest / 'COMPLETE.json').exists():
                d = load(spec, 'outer')
                d['case'] = spec['case']
                d['input_sha256'] = spec['outer_sha256']
                choice = json.loads((src / 'SEALED_SELECTION.json').read_bytes())
                ref = np.load(src / 'PREDICTIONS.npz', allow_pickle=False)
                replays = []
                dest.mkdir(parents=True, exist_ok=True)
                for (j, seed) in enumerate(c['seeds']):
                    cp = torch.load(src / f'CHECKPOINT_{seed}.pt', map_location='cpu', weights_only=True)
                    cp['model'] = 'MM'
                    cp['equivalent_source_checkpoint_sha256'] = v.sha(src / f'CHECKPOINT_{seed}.pt')
                    torch.save(cp, dest / f'CHECKPOINT_{seed}.pt')
                    (rec, yp, beta) = stable.replay_existing(d, 'MM', choice, dest / f'CHECKPOINT_{seed}.pt', source, mm)
                    err = float(abs(yp - ref['predictions'][j]).max())
                    assert err < 1e-05
                    replays.append(dict(seed=seed, max_pp=err, source_checkpoint_sha256=cp['equivalent_source_checkpoint_sha256']))
                for f in ['INNER_LEARNING_CURVES.json', 'SEALED_SELECTION.json', 'PREDICTIONS.npz']:
                    shutil.copyfile(src / f, dest / f)
                rec = json.loads((src / 'COMPLETE.json').read_bytes())
                rec.update(model='MM', equivalent_source_model='MM_VIDEO8', reuse_CUDA_replays=replays, new_training_executed=False)
                v.save(dest / 'COMPLETE.json', rec)
                del d
                gc.collect()
                torch.cuda.empty_cache()
            stable.run_case(spec, c, source, mm)
        v.save(OUT / 'TRAINING_COMPLETE.json', dict(status='ALL15x64PREDICTIONS_COMPLETE', cases=64, models=15, seconds=time.perf_counter() - start, outer_outcomes_opened=False))
    except Exception as e:
        v.save(OUT / 'FAILED.json', dict(error_type=type(e).__name__, outer_outcomes_opened=False))
        raise
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
