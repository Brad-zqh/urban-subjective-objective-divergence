"""P1 fixed-checkpoint GPU inference for registered raw-unit planning actions."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[3]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['TEMP'] = _release_path('RUNTIME_ROOT', '.')
os.environ['TMP'] = _release_path('RUNTIME_ROOT', '.')
from pathlib import Path
from hashlib import sha256
import json, sys, time, gc, traceback, subprocess
import numpy as np, torch
import argparse, shutil
H = Path(__file__).resolve().parent
sha = lambda p: sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())

def write(p, x):
    q = p.with_suffix('.pending')
    q.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    q.replace(p)

def main():
    global O, MODEL, MEAS, BUNDLE, recovered, INPUTS
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', type=Path, default=H.parent)
    ap.add_argument('--model-root', type=Path)
    ap.add_argument('--inputs', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--cases', nargs='+')
    args = ap.parse_args()
    BUNDLE = args.bundle
    O = args.output or BUNDLE / 'postprocess/planning'
    INPUTS = args.inputs or BUNDLE / 'postprocess/planning'
    O.mkdir(exist_ok=True, parents=True)
    MODEL = args.model_root or BUNDLE / 'benchmark'
    MEAS = BUNDLE / 'inputs'
    sys.path.insert(0, str(BUNDLE))
    import benchmark as entry
    entry.configure(O / 'model_loader')
    recovered = entry.recovered
    cfg = entry.freeze()
    cfg = dict(cfg, case_specs=[entry.mapped(s) for s in cfg['case_specs']])
    for name in ['FROZEN_PROTOCOL.json', 'INPUTS_COMPLETE.json']:
        if INPUTS / name != O / name:
            shutil.copyfile(INPUTS / name, O / name)
    protocol = read(O / 'FROZEN_PROTOCOL.json')
    prepared = read(O / 'INPUTS_COMPLETE.json')
    assert prepared['protocol_sha256'] == sha(O / 'FROZEN_PROTOCOL.json')
    assert protocol['model_protocol_sha256'] == sha(BUNDLE / 'FROZEN_MATCHED_SERIES.json')
    assert len(prepared['cases']) == 64 and len(prepared['scenario_order']) == 12
    for r in prepared['cases']:
        assert sha(INPUTS / r['path']) == r['sha256'] and r['baseline_O_reconstruction_max_error'] < 1e-07
    entry = O / 'INFERENCE_ENTRY.json'
    entrydata = {'entry': str(Path(__file__)), 'sha256': sha(__file__), 'protocol_sha256': sha(O / 'FROZEN_PROTOCOL.json'), 'new_training': 0, 'original_health_targets_opened': False}
    if entry.exists():
        assert read(entry) == entrydata
    else:
        write(entry, entrydata)
    assert torch.cuda.is_available(), 'No CPU fallback'
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.08)
    probe = torch.tensor([1.0, 2.0], device='cuda', requires_grad=True)
    probe.square().sum().backward()
    assert probe.grad.is_cuda and torch.isfinite(probe.grad).all()
    del probe
    w = recovered.w
    runtime = w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.1)
    source = w.author.authors()
    mm = w.old.original_worker()
    lookup = {r['case']: r for r in prepared['cases']}
    lock = O / 'RUN.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    completed = []
    begin = time.perf_counter()
    try:
        for spec in cfg['case_specs']:
            if args.cases and spec['case'] not in args.cases:
                continue
            case = spec['case']
            out = O / 'inference' / case
            out.mkdir(exist_ok=True, parents=True)
            done = out / 'COMPLETE.json'
            if done.exists():
                r = read(done)
                assert r['protocol_sha256'] == sha(O / 'FROZEN_PROTOCOL.json') and sha(out / 'PROJECTIONS.npz') == r['output_sha256']
                completed.append(r)
                continue
            started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            data = recovered.load(spec, 'outer')
            n = data['n']
            x = data['native_x']
            rec = read(MODEL / 'runs' / case / 'MM/COMPLETE.json')
            normrec = read(MEAS / case / 'COMPLETE.json')
            start = normrec['control_prefix']
            dstart = start + len(cfg['dimensions'])
            with np.load(MEAS / case / 'MEASUREMENT_SOURCE.npz', allow_pickle=False) as a:
                raw = {k: a[k].copy() for k in ['raw_o', 'raw_s', 'rank_center', 'rank_scale']}
            with np.load(INPUTS / lookup[case]['path'], allow_pickle=False) as a:
                act = {k: a[k].copy() for k in a.files}
            assert np.allclose(raw['raw_o'][n:], act['baseline_o'], equal_nan=True, atol=1e-07, rtol=0)
            with np.load(MODEL / 'runs' / case / 'MM/PREDICTIONS.npz', allow_pickle=False) as a:
                saved = a['predictions'].copy()
            center = torch.tensor(raw['rank_center'], device='cuda', dtype=torch.float32)
            scale = torch.tensor(raw['rank_scale'], device='cuda', dtype=torch.float32)
            stensors = torch.tensor(raw['raw_s'][n:], device='cuda', dtype=torch.float32)
            seed_results = []
            proof = []
            forward_count = 0
            gpu_seconds = 0.0
            for (si, seed) in enumerate(cfg['seeds']):
                cp = MODEL / 'runs' / case / 'MM' / f'CHECKPOINT_{seed}.pt'
                assert sha(cp) == rec['refits'][si]['checkpoint_sha256']
                (model, opt, predict) = recovered.make_model(data, 'MM', rec['selected']['recipe'], source, mm)
                model.load_state_dict(torch.load(cp, map_location='cpu', weights_only=True)['state_dict'])
                model.eval()
                assert all((p.is_cuda for p in model.parameters()))
                block = {k: v for (k, v) in data.items() if isinstance(v, torch.Tensor)}
                block['x'] = x
                block['xyz'] = block['xyz'].double()
                (st, dist, anchor) = w.old.prepare((block, n, data['relation_sizes']), 'x', (0.5, 0.5), 1.0, mm)

                def evaluate(design):
                    return model.output(design, dist, st, data['context'], data['video_auxiliary'], data['pairs'], data['relation_sizes'], n, anchor, fit=False)[0][n:]
                tick = torch.cuda.Event(enable_timing=True)
                tock = torch.cuda.Event(enable_timing=True)
                tick.record()
                with torch.no_grad():
                    base = evaluate(x)
                replay = float(abs(base.cpu().numpy() - saved[si]).max())
                assert replay < 1e-05, (case, seed, replay)
                results = []
                for (k, scenario) in enumerate(prepared['scenario_order']):
                    action = next((a for a in protocol['actions'] if a['id'] == scenario['action']))
                    affected = [cfg['dimensions'].index(d) for d in action['dimensions']]
                    changed = x.clone()
                    changed_any = False
                    for j in affected:
                        mask = act['supported'][k] & np.isfinite(act['new_o'][k, :, j]) & (abs(act['new_o'][k, :, j] - raw['raw_o'][n:, j]) > 1e-12)
                        if not mask.any():
                            continue
                        changed_any = True
                        mask = torch.tensor(mask, device='cuda')
                        new_o = torch.tensor(act['new_o'][k, :, j], device='cuda', dtype=torch.float32)
                        new_m = (stensors[:, j] + new_o) / 2
                        new_d = stensors[:, j] - new_o
                        changed[n:, start + j] = torch.where(mask, (new_m - center[0, j]) / scale[0, j], x[n:, start + j])
                        changed[n:, dstart + j] = torch.where(mask, (new_d - center[1, j]) / scale[1, j], x[n:, dstart + j])
                    assert torch.equal(changed[:n], x[:n])
                    with torch.no_grad():
                        delta = evaluate(changed) - base if changed_any else torch.zeros_like(base)
                    forward_count += int(changed_any)
                    assert delta.is_cuda and torch.isfinite(delta).all()
                    values = delta.cpu().numpy()
                    values[~act['supported'][k]] = np.nan
                    results.append(values)
                tock.record()
                torch.cuda.synchronize()
                gpu_seconds += tick.elapsed_time(tock) / 1000
                seed_results.append(np.array(results))
                proof.append({'seed': seed, 'checkpoint_sha256': sha(cp), 'factual_replay_max_error_pp': replay, 'parameters_cuda': True, 'changed_fitting_rows': 0})
                del model, opt, predict, block, st, dist, anchor, base, changed
                gc.collect()
                torch.cuda.empty_cache()
            arr = np.stack(seed_results)
            assert np.array_equal(np.isnan(arr), np.broadcast_to(~act['supported'], arr.shape))
            file = out / 'PROJECTIONS.npz'
            np.savez_compressed(file, seed_delta=arr, delta=arr.mean(0), prediction=saved.mean(0), ids=act['ids'], year=act['year'], supported=act['supported'], realised_dose=act['realised_dose'])
            r = {'case': case, 'output_sha256': sha(file), 'protocol_sha256': sha(O / 'FROZEN_PROTOCOL.json'), 'input_sha256': lookup[case]['sha256'], 'seeds': proof, 'held_rows': len(act['ids']), 'scenario_forward_calls': forward_count, 'gpu_timed_seconds': gpu_seconds, 'wall_seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'new_training': 0, 'health_targets_opened': False, 'optimizer_steps': 0}
            write(done, r)
            completed.append(r)
            if case == 'C01':
                write(O / 'ADMISSION.json', {'status': 'passed', 'device': torch.cuda.get_device_name(), 'software_cuda_forward_backward': True, 'factual_replays': proof, 'protocol_sha256': sha(O / 'FROZEN_PROTOCOL.json'), 'first_case_twelve_targets_completed': True, 'new_training': 0})
            write(O / 'RUN_STATE.json', {'status': 'running', 'pid': os.getpid(), 'completed_cases': len(completed), 'last_case': case, 'elapsed_seconds': time.perf_counter() - begin, 'new_training': 0, 'held_targets_opened': False})
            print(json.dumps({'case': case, 'seconds': r['wall_seconds'], 'gpu_seconds': gpu_seconds, 'replay': max((p['factual_replay_max_error_pp'] for p in proof))}), flush=True)
            del data
            gc.collect()
            torch.cuda.empty_cache()
        write(O / ('COMPLETE.json' if len(completed) == 64 else 'PARTIAL_COMPLETE.json'), {'status': 'complete' if len(completed) == 64 else 'partial_complete', 'cases': completed, 'case_count': len(completed), 'checkpoint_replays': 3 * len(completed), 'scenario_count': 12, 'protocol_sha256': sha(O / 'FROZEN_PROTOCOL.json'), 'entry_sha256': sha(__file__), 'wall_seconds': time.perf_counter() - begin, 'new_training': 0, 'health_targets_opened': False, 'original_VAL_TEST_unchanged': True})
        write(O / 'RUN_STATE.json', {'status': 'complete', 'pid': os.getpid(), 'completed_cases': len(completed), 'elapsed_seconds': time.perf_counter() - begin, 'new_training': 0})
    except Exception as e:
        write(O / 'RUN_STATE.json', {'status': 'failed', 'pid': os.getpid(), 'completed_cases': len(completed), 'error': repr(e), 'traceback': traceback.format_exc(), 'new_training': 0})
        raise
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
