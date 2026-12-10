"""Registered video8 refits; CUDA only, original geographic splits, sealed outer Y."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, hashlib, shutil, gc, time, argparse, subprocess
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np, torch
R = Path(__file__).resolve().parent
G = R.parent
BASE = G / 'environment8_recovered_20261126'
OUT = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_alignment_20261208'))
sys.path.insert(0, str(G / 'gnnwr_series_benchmark_20261121'))
import run_recovered_core_series as recovered
import run_matched_series as w
import run_stable_registered_series as stable
ARMS = ['MM_AV51', 'MM_VIDEO8', 'MM_VIDEO8_COVERAGE', 'MM_NO_VIDEO']
OLD_LOAD = recovered.load

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, x):
    w.write(p, x)

def cfg():
    p = json.loads((R / 'FROZEN_VIDEO8_PROTOCOL.json').read_bytes())
    inputs = json.loads((R / 'INPUTS_COMPLETE.json').read_bytes())
    assert inputs['status'] == 'PREPARED_all128_designs_on_CUDA'
    parent = json.loads((BASE / 'FROZEN_MATCHED_SERIES.json').read_bytes())
    c = dict(parent)
    specs = []
    features = {r['case']: r for r in inputs['records']}
    for old in parent['case_specs']:
        s = dict(old)
        for which in ['inner', 'outer']:
            name = s['case'] + ('_I1' if which == 'inner' else '')
            s['source_' + which + '_sha256'] = s[which + '_sha256']
            s[which] = str(BASE / s[which])
            s[which + '_fitting_targets'] = str(BASE / s[which + '_fitting_targets'])
            s[which + '_video8'] = features[name]['path']
            s[which + '_video8_sha256'] = features[name]['sha256']
            s[which + '_sha256'] = hashlib.sha256((s['source_' + which + '_sha256'] + features[name]['sha256'] + sha(R / 'FROZEN_VIDEO8_PROTOCOL.json')).encode()).hexdigest()
        specs.append(s)
    c.update(classical=[], author_models=[], mm_models=ARMS, case_specs=specs, measurement_version='original8domain numeric inputs plus registered18field video8 branch', video8_protocol_sha256=sha(R / 'FROZEN_VIDEO8_PROTOCOL.json'), video8_input_manifest_sha256=sha(R / 'INPUTS_COMPLETE.json'), worker_sha256=sha(__file__), output=str(OUT), backend='localRTX5070Ti_GPU_fallback_after_A800_metadata_failure')
    file = OUT / 'FROZEN_MATCHED_VIDEO8.json'
    if file.exists():
        assert json.loads(file.read_bytes()) == c, 'Registered experiment changed'
    else:
        save(file, c)
    return c

def load(spec, which):
    old = dict(spec)
    old[which + '_sha256'] = spec['source_' + which + '_sha256']
    data = OLD_LOAD(old, which)
    path = Path(spec[which + '_video8'])
    assert sha(path) == spec[which + '_video8_sha256']
    with np.load(path, allow_pickle=False) as a:
        assert int(a['n']) == data['n'] and len(a['ids']) == len(data['x'])
        data['video8'] = torch.as_tensor(a['video8'], dtype=torch.float32, device='cuda')
    return data

def make_model(data, name, recipe, source, mm):
    assert name in ARMS
    use = dict(data)
    if name.startswith('MM_VIDEO8'):
        av = data['video8'].clone()
        if name == 'MM_VIDEO8_COVERAGE':
            av[:, :8] = 0
        use['video_auxiliary'] = av
        native = 'MM'
    else:
        native = 'MM_no_video' if name == 'MM_NO_VIDEO' else 'MM'
    return recovered.make_model(use, native, recipe, source, mm)

def setup():
    assert torch.cuda.is_available(), 'GPU required; no CPU fallback'
    runtime = w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.25)
    recovered.OUT = OUT
    recovered.MEAS = BASE / 'inputs'
    recovered.configure()
    w.R = OUT
    w.load = load
    w.make_model = make_model
    w.MM_MODELS = ARMS
    w.SEEDS = [20261121, 20261122, 20261123]
    OUT.mkdir(exist_ok=True, parents=True)
    policy = BASE / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json'
    shutil.copyfile(policy, OUT / policy.name)
    runtime.update(actual_allocator_fraction=0.25, A800_probe='metadata_connection_not_qualified', local_GPU_fallback=True, CPU_fallback=False, PID=os.getpid(), created_UTC=datetime.now(timezone.utc).isoformat(), worker_sha256=sha(__file__))
    save(OUT / 'CUDA_RUNTIME.json', runtime)
    return (runtime, w.author.authors(), w.old.original_worker())

def admit(c, source, mm):
    data = load(c['case_specs'][0], 'inner')
    records = []
    for arm in ARMS:
        (rec, pred, beta, state) = stable.train(data, arm, c['mm_recipes'][0], 8, source, mm, c['seeds'][0], False)
        assert rec['all_training_devices_cuda'] and rec['actual_checkpoint_epoch'] == 8
        (model, opt, predict) = make_model(data, arm, c['mm_recipes'][0], source, mm)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            again = np.concatenate([predict(slice(j, j + 256))[0].cpu().numpy() for j in range(data['n'], len(data['full_x']), 256)])
        error = float(np.max(np.abs(again - pred)))
        assert error < 0.0001
        records.append(dict(arm=arm, CUDA_forward_backward=True, loss_and_gradients_on_CUDA=True, replay_max_pp=error, seconds=rec['seconds'], peak_allocated_bytes=rec['peak_allocated_bytes']))
        del model, opt, predict, state
        gc.collect()
        torch.cuda.empty_cache()
    save(OUT / 'CUDA_ADMISSION.json', dict(status='PASS_real_four_arm_CUDA_and_replay', worker_sha256=sha(__file__), protocol_sha256=sha(R / 'FROZEN_VIDEO8_PROTOCOL.json'), records=records, outer_outcomes_opened=False))
    print(json.dumps(dict(status='CUDA_ADMISSION_PASS', records=records)), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['admit', 'run'])
    ap.add_argument('--cases', nargs='+')
    a = ap.parse_args()
    (runtime, source, mm) = setup()
    c = cfg()
    if a.mode == 'admit':
        admit(c, source, mm)
        return
    receipt = json.loads((OUT / 'CUDA_ADMISSION.json').read_bytes())
    assert receipt['worker_sha256'] == sha(__file__) and receipt['protocol_sha256'] == sha(R / 'FROZEN_VIDEO8_PROTOCOL.json')
    lock = OUT / 'RUN.lock'
    with lock.open('x') as f:
        f.write(json.dumps(dict(pid=os.getpid(), created_UTC=runtime['created_UTC'], worker_sha256=sha(__file__))))
    start = time.perf_counter()
    try:
        for s in c['case_specs']:
            if a.cases and s['case'] not in a.cases:
                continue
            stable.run_case(s, c, source, mm)
        save(OUT / 'TRAINING_COMPLETE.json', dict(status='ALL_REGISTERED_PREDICTIONS_COMPLETE', cases=a.cases or 64, arms=ARMS, seconds=time.perf_counter() - start, outer_outcomes_opened=False))
    except Exception as exc:
        save(OUT / 'FAILED.json', dict(status='STOPPED', error_type=type(exc).__name__, outer_outcomes_opened=False))
        raise
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
