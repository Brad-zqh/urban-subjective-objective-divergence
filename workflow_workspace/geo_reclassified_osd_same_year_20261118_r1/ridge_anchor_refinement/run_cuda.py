"""Use frozen fit/tune packs to test an L2-regularized GTWR anchor on CUDA."""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
from time import perf_counter
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
OLD = ROOT / 'nonlinear_refinement'
PACK = ROOT / 'nested_refinement' / 'FIT_INPUT_LOCAL_ONLY'
EXPORTED = ROOT / 'A800_OFFLINE_REUSE'
CASES = OUT / 'cases'
LAMBDAS = (0.001, 0.01, 0.1, 1.0)
ARMS = ('MM', 'MM_no_D', 'MM_no_GTGNN', 'MM_no_GTNNWR', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill')
FIELDS = ('x', 'x_no_d', 'x_no_video', 'x_coverage', 'x_no_fill')
REPRESENTATIVES = dict(zip(FIELDS, ('MM', 'MM_no_D', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill'), strict=True))

def read(path: Path) -> dict:
    return json.loads(path.read_bytes())

def point() -> str:
    return datetime.now(timezone.utc).isoformat()

def original_worker():
    spec = importlib.util.spec_from_file_location('accepted_worker', OLD / 'worker.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def kernels_and_packs():
    plan = read(ROOT / 'FROZEN_DESIGN.json')
    assert plan['original_val_rows'] == plan['outer_test_rows'] == 0
    cases = {item['case']: item for item in plan['design_files']}
    assert len(cases) == 64
    groups = {}
    original = {}
    by_role = read(OLD / 'CUDA_ACCEPTANCE.json')
    for role in by_role:
        contract = read(EXPORTED / 'job_records' / OLD.name / role / 'contract.json')
        for row in contract['cases']:
            name = row['case']
            assert name in cases and name not in groups
            groups[name] = row
        for row in by_role[role]['end']['cases']:
            assert row['case'] not in original
            original[row['case']] = row
    assert set(cases) == set(groups) == set(original)
    specs = []
    for name in sorted(cases):
        (group, metrics) = (groups[name], original[name])
        assert group['sha256'] == metrics['input_sha256']
        assert [i['case'] for i in group['inners']] == [name + f'_I{j}' for j in (1, 2, 3)]
        specs.append((name, group, metrics))
    return specs

def normalized_moments(block, field, key, w, held_only):
    (data, n, _) = block
    (x, fit) = (data[field], data[field][:n].double())
    if held_only:
        x = x[n:]
    (space, time) = w.distance(data['xyz'], n)
    if held_only:
        (space, time) = (space[n:], time[n:])
    width = min(n, max(x.shape[1] + 2, int(np.ceil(n * key[0]))))
    separation = torch.hypot(space, key[1] * time)
    bw = separation.kthvalue(width, dim=1).values.clamp_min(1e-06)
    weights = torch.exp(-0.5 * (separation / bw[:, None]).square())
    if not held_only:
        i = torch.arange(n, device=fit.device)
        weights[i, i] = 0
    weights /= weights.sum(1, keepdim=True)
    moments = torch.cat(((fit[:, :, None] * fit[:, None, :]).flatten(1), fit * data['y_fit'][:, None]), dim=1)
    p = fit.size(1)
    aggregated = weights @ moments
    return (aggregated[:, :p * p].reshape(-1, p, p), aggregated[:, p * p:, None], x)

def solve(moments, penalties):
    (gram, rhs, _) = moments
    p = gram.size(-1)
    regularizer = torch.eye(p, dtype=gram.dtype, device=gram.device)
    regularizer[0, 0] = 0
    return [torch.linalg.solve(gram + a * regularizer, rhs).squeeze(-1) for a in penalties]

def anchor_tuning(blocks, field, key, w):
    sse = np.zeros(len(LAMBDAS))
    for block in blocks:
        moments = normalized_moments(block, field, key, w, held_only=True)
        query = moments[-1].double()
        for (i, coefficients) in enumerate(solve(moments, LAMBDAS)):
            residual = (query * coefficients).sum(1) - block[0]['y_tune']
            sse[i] += residual.square().sum().item()
    return (LAMBDAS[int(sse.argmin())], sse.tolist())

def prepare(block, field, key, penalty, w):
    (data, n, _) = block
    x = data[field]
    st = data['xyz'].float()
    st = (st - st[:n].mean(0)) / st[:n].std(0, unbiased=False).clamp_min(1.0)
    (s, t) = w.distance(data['xyz'], n)
    distances = torch.stack((s / s[:n].std().clamp_min(1.0), t / t[:n].std().clamp_min(1.0)), dim=2).float()
    (solution,) = solve(normalized_moments(block, field, key, w, held_only=False), (penalty,))
    assert x.is_cuda and st.is_cuda and distances.is_cuda and solution.is_cuda and solution.isfinite().all()
    return (st, distances, solution.float())

def fit_case(name, contract, previous, w, target):
    start = perf_counter()
    sub = target / name
    sub.mkdir(parents=True, exist_ok=True)
    outer = w.load(PACK / f'{name}_fit.npz', contract['sha256'])
    inners = [w.load(PACK / f"{row['case']}_fit.npz", row['sha256']) for row in contract['inners']]
    assert 'y_tune' not in outer[0]
    assert all(('y_tune' in x[0] for x in inners))
    n = outer[1]
    assert torch.all(outer[0]['x'][:, 0] == 1.0)
    cache = {}
    chosen = {}
    tune_info = {}
    old_choices = previous['choices']
    for field in FIELDS:
        key = tuple(old_choices[REPRESENTATIVES[field]]['kernel'])
        assert all((tuple(old_choices[arm]['kernel']) == key for arm in ARMS if w.VARIANTS.get(arm, 'x') == field))
        alias = next((f for (f, k) in chosen.items() if k == key and all((torch.equal(block[0][field], block[0][f]) for block in [*inners, outer]))), None)
        if alias:
            tune_info[field] = tune_info[alias]
            cache[field] = cache[alias]
        else:
            (lam, losses) = anchor_tuning(inners, field, key, w)
            tune_info[field] = dict(kernel=list(key), penalty=lam, inner_anchor_sse=losses)
            cache[field] = [prepare(b, field, key, lam, w) for b in [*inners, outer]]
        chosen[field] = key
    predictions = {'RGTWR': (cache['x'][-1][2][n:] * outer[0]['x'][n:]).sum(1).cpu().numpy()}
    states = {}
    choices = {}
    cuda_seconds = 0.0
    seed = 181100 + int(name[1:3])
    for arm in ARMS:
        field = w.VARIANTS.get(arm, 'x')
        key = chosen[field]
        losses = np.zeros(len(w.CANDIDATES))
        for (j, block) in enumerate(inners):
            for i in range(len(w.CANDIDATES)):
                (pred, _, _, _, runtime) = w.fit_one(block, arm, key, i, seed + j, cache[field][j])
                losses[i] += (pred.double() - block[0]['y_tune']).square().sum().item()
                cuda_seconds += runtime
        selection = int(losses.argmin())
        (pred, beta, state, args, runtime) = w.fit_one(outer, arm, key, selection, seed, cache[field][-1])
        cuda_seconds += runtime
        predictions['R' + arm] = pred.detach().cpu().numpy()
        states[arm] = state
        choices[arm] = dict(selected=selection, steps=w.CANDIDATES[selection][0], magnitude=w.CANDIDATES[selection][1], inner_sse=losses.tolist())
        if arm == 'MM':
            replay = w.Regression(n, outer[0]['x'].size(1), outer[0]['context'].size(1), arm).cuda().eval()
            replay.magnitude = w.CANDIDATES[selection][1]
            replay.load_state_dict(state)
            with torch.no_grad():
                recovered = replay.output(*args, fit=False)[0][n:]
            assert torch.allclose(recovered, pred, rtol=0, atol=1e-06)
            predictions['RMM_beta'] = beta.detach().cpu().numpy()
    temp = sub / 'predictions.pending.npz'
    np.savez_compressed(temp, **predictions)
    temp.replace(sub / 'PREDICTIONS.npz')
    temp = sub / 'checkpoint.pending'
    torch.save(states, temp)
    temp.replace(sub / 'CHECKPOINT.pt')
    return dict(case=name, utc=point(), numeric_fit_sha256=contract['sha256'], inner_hashes=[i['sha256'] for i in contract['inners']], held_rows=len(predictions['RGTWR']), penalty_by_field=tune_info, choices=choices, cuda_seconds=cuda_seconds, seconds=perf_counter() - start, prediction_sha256=w.digest(sub / 'PREDICTIONS.npz'), checkpoint_sha256=w.digest(sub / 'CHECKPOINT.pt'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'run'))
    args = parser.parse_args()
    lock = OUT / 'run.lock'
    with lock.open('x', encoding='utf-8') as state:
        state.write(str(os.getpid()))
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. GPU fit stopped.')
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        w = original_worker()
        original_sha = w.digest(OLD / 'worker.py')
        assert w.digest(OLD / 'worker.py') == read(ROOT / 'framework/CODE_INPUT_AUDIT.json')['worker_raw_sha256']
        experiment = dict(protocol_sha256=w.digest(OUT / 'PROTOCOL.md'), runner_sha256=w.digest(Path(__file__)), old_worker_sha256=original_sha, frozen_plan_sha256=w.digest(ROOT / 'FROZEN_DESIGN.json'), seed_base=181100, lambdas=LAMBDAS, arms=ARMS, modes=w.smoke(), utc=point(), pid=os.getpid())
        specs = kernels_and_packs()
        target = OUT / 'smoke' if args.mode == 'smoke' else CASES
        if args.mode == 'smoke':
            specs = specs[:1]
        target.mkdir(exist_ok=True)
        frozen = target / 'ADMISSION.json'
        if frozen.exists():
            recorded = read(frozen)
            keys = ('protocol_sha256', 'runner_sha256', 'old_worker_sha256', 'frozen_plan_sha256', 'lambdas', 'arms')
            assert all((recorded[k] == json.loads(json.dumps(experiment[k])) for k in keys))
        else:
            w.save_json(frozen, experiment)
        print(json.dumps(experiment), flush=True)
        total = perf_counter()
        for (i, (name, contract, previous)) in enumerate(specs, 1):
            metrics = target / name / '_METRICS.json'
            if metrics.exists():
                value = read(metrics)
                assert value['numeric_fit_sha256'] == contract['sha256']
                for (key, filename) in (('prediction_sha256', 'PREDICTIONS.npz'), ('checkpoint_sha256', 'CHECKPOINT.pt')):
                    assert value[key] == w.digest(metrics.parent / filename)
            else:
                value = fit_case(name, contract, previous, w, target)
                w.save_json(metrics, value)
            print(f"{i:02d}/{len(specs)} {name} fit {value['seconds']:.1f}s GPU {value['cuda_seconds']:.1f}s | lambda {value['penalty_by_field']['x']['penalty']}", flush=True)
        w.save_json(target / 'COMPLETE.json', dict(blocks=len(specs), elapsed=perf_counter() - total, utc=point()))
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
