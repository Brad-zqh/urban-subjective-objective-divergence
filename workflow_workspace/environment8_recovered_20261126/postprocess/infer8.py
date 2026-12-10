"""Eight-domain frozen-checkpoint inference; exact existing explanation operators."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
from pathlib import Path
import argparse, gc, hashlib, json, sys, time
import numpy as np, torch
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())

def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix('.pending')
    q.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    q.replace(p)

def protocol():
    cfg = read(BUNDLE / 'FROZEN_MATCHED_SERIES.json')
    assert cfg['dimensions'] == ['D1', 'D2', 'D3', 'D4', 'D6', 'D7', 'D8', 'D10']
    obj = dict(model='MM', architecture='Frozen eight-domain middle fusion;all64directions and3seeds;no outcome-driven model selection', model_protocol_sha256=sha(BUNDLE / 'FROZEN_MATCHED_SERIES.json'), dimensions=cfg['dimensions'], seeds=cfg['seeds'], cases=64, checkpoint_scope='Existing selected final3seeds per64registered directions;arithmetic response means', source_sha256=dict(worker=sha(__file__), benchmark=sha(BUNDLE / 'benchmark.py')), D_curves='Seven pooled fitting-side5th-95th percentile D settings;M fixed;clip D to joint O/S rank support;realized D saved', planning='Adverse O rank minus0.025/0.05/0.10,floor at fitting-sideP05;S fixed;recompute M,D', gradients='Autograd own-row derivative divided by exact fitting M/D scale;fixed beta kept separately;fitting-active actual pairs only', graph='One frozen message block attenuated to0.5 and0;source,ST,numeric,anchor fixed;receiving support andDgradient contrasts saved', anchor='Factual fitted-side anchor and geometry held fixed', missingness='Unsupported dimensional effects remainNaN;allheldrows retained', uncertainty='Empirical direction/seed variation;overlapping directions not independent', replay_gate_pp=1e-05, gradient_finite_difference_gate_pp_per_rank=0.005, health_model_refits=0, held_outcome_access=False, original_VAL_TEST_unchanged=True, proxy_analysis=True, formal=False)
    f = HERE / 'FROZEN_EXPLANATION_PROTOCOL.json'
    if f.exists():
        assert read(f) == obj, 'Inference protocol changed'
    else:
        write(f, obj)
    return (dict(cfg, case_specs=[entry.mapped(s) for s in cfg['case_specs']]), obj)

def one_case(spec, cfg, admission=False):
    w = recovered.w
    name = spec['case']
    dest = HERE / 'inference' / name
    done = dest / 'COMPLETE.json'
    if done.exists():
        receipt = read(done)
        accepted = {sha(HERE / 'FROZEN_EXPLANATION_PROTOCOL.json')}
        history = HERE / 'SOFTWARE_AMENDMENTS.jsonl'
        if history.exists():
            accepted.update((json.loads(line)['previous_protocol_sha256'] for line in history.read_text(encoding='utf8').splitlines()))
        assert receipt['protocol_sha256'] in accepted
        assert sha(dest / 'PREDICTIONS.npz') == receipt['explanation_sha256']
        return receipt
    started = time.perf_counter()
    data = recovered.load(spec, 'outer')
    n = data['n']
    x = data['native_x']
    N = len(x)
    h = N - n
    mfile = MEAS / name / 'MEASUREMENT_SOURCE.npz'
    mrec = read(MEAS / name / 'COMPLETE.json')
    assert sha(mfile) == mrec['measurement_source_sha256']
    with np.load(mfile, allow_pickle=False) as a:
        raw = {k: a[k].copy() for k in a.files}
    assert int(raw['n']) == n and np.array_equal(raw['years'], data['xyz'][:, 2].cpu().numpy())
    dims = len(cfg['dimensions'])
    start = mrec['control_prefix']
    dstart = start + dims
    assert start in [15, 21] and x.shape[1] == start + 3 * dims + 5 and (raw['dimensions'].tolist() == cfg['dimensions'])
    active = np.array([np.where(np.isfinite(raw[key][:n]), raw[key][:n] - raw['rank_center'][k], 0.0).std(0) > 1e-08 for (k, key) in enumerate(['raw_m', 'raw_d'])], dtype=bool)
    valid = raw['pair_valid'].astype(bool) & active.all(0)[None, :]
    center = torch.tensor(raw['rank_center'], device='cuda', dtype=torch.float32)
    scale = torch.tensor(raw['rank_scale'], device='cuda', dtype=torch.float32)
    tensors = {k: torch.tensor(raw[k], device='cuda', dtype=torch.float32) for k in ['raw_m', 'raw_d', 'raw_o', 'raw_s']}
    valid_t = torch.tensor(valid, device='cuda')
    source = w.author.authors()
    mm = w.old.original_worker()
    folder = MODEL / 'runs' / name / 'MM'
    modelrec = read(folder / 'COMPLETE.json')
    assert sha(folder / 'PREDICTIONS.npz') == modelrec['prediction_sha256']
    with np.load(folder / 'PREDICTIONS.npz', allow_pickle=False) as a:
        saved_pred = a['predictions'].copy()
        saved_beta = a['coefficients'].copy()
    base_all = []
    beta_all = []
    grad_all = []
    fixed_all = []
    curves_all = []
    planning_all = []
    graph_all = []
    graph_grad_all = []
    proof = []
    grid = np.full((dims, 7), np.nan, np.float32)
    realized = np.full((dims, 7, h), np.nan, np.float32)
    receives = np.zeros((4, h), bool)
    for (k, pairs) in enumerate(data['pairs'].split(data['relation_sizes'], dim=0)):
        if len(pairs):
            ids = pairs[pairs[:, 2] != 0, 0].long().cpu().numpy()
            ids = ids[(ids >= n) & (ids < N)] - n
            receives[k, ids] = True
    for (i, seed) in enumerate(cfg['seeds']):
        checkpoint = folder / f'CHECKPOINT_{seed}.pt'
        assert sha(checkpoint) == modelrec['refits'][i]['checkpoint_sha256']
        (model, opt, predict) = recovered.make_model(data, 'MM', modelrec['selected']['recipe'], source, mm)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'])
        model.eval()
        assert all((p.is_cuda for p in model.parameters()))
        block = {k: v for (k, v) in data.items() if isinstance(v, torch.Tensor)}
        block['x'] = x
        block['xyz'] = block['xyz'].double()
        (st, dist, anchor) = w.old.prepare((block, n, data['relation_sizes']), 'x', (0.5, 0.5), 1.0, mm)
        av = data['video_auxiliary']

        def evaluate(design):
            (yp, beta) = model.output(design, dist, st, data['context'], av, data['pairs'], data['relation_sizes'], n, anchor, fit=False)
            return (yp[n:], beta[n:])
        with torch.no_grad():
            (base, beta) = evaluate(x)
        replay = float(abs(base.cpu().numpy() - saved_pred[i]).max())
        betaerr = float(abs(beta.cpu().numpy() - saved_beta[i]).max())
        assert replay < 1e-05 and betaerr < 1e-05, (name, seed, replay, betaerr)

        def gradients():
            leaf = x.detach().clone().requires_grad_(True)
            (yp, _) = evaluate(leaf)
            out = torch.autograd.grad(yp.sum(), leaf)[0][n:, start:start + 2 * dims] / scale.flatten()
            assert torch.isfinite(out).all()
            return out.detach()
        grad = gradients()
        fixed = beta[:, start:start + 2 * dims] / scale.flatten()
        finite_diff = []
        if admission:
            for j in range(dims):
                eligible = np.flatnonzero(valid[n:, j])
                if not len(eligible):
                    continue
                row = int(eligible[0])
                col = dstart + j
                delta = 0.001
                hi = x.clone()
                lo = x.clone()
                hi[n + row, col] += delta / scale[1, j]
                lo[n + row, col] -= delta / scale[1, j]
                with torch.no_grad():
                    fd = (evaluate(hi)[0][row] - evaluate(lo)[0][row]) / (2 * delta)
                err = float(abs(fd - grad[row, dims + j]))
                assert err < 0.005, (name, seed, j, 'D finite difference', err)
                finite_diff.append(dict(dimension=cfg['dimensions'][j], row=row, error=err))
        curves = np.full((dims, 7, h), np.nan, np.float32)
        planning = np.full((dims, 3, h), np.nan, np.float32)

        def held_change(j, assigned_d, mask, assigned_m=None):
            changed = x.clone()
            changed[n:, dstart + j] = torch.where(mask, (assigned_d - center[1, j]) / scale[1, j], x[n:, dstart + j])
            if assigned_m is not None:
                changed[n:, start + j] = torch.where(mask, (assigned_m - center[0, j]) / scale[0, j], x[n:, start + j])
            with torch.no_grad():
                delta = evaluate(changed)[0] - base
            assert torch.isfinite(delta).all()
            return torch.where(mask, delta, float('nan')).cpu().numpy()
        for j in range(dims):
            ref = tensors['raw_d'][:n, j][valid_t[:n, j]]
            mask = valid_t[n:, j]
            if len(ref) < 2 or not bool(mask.any()):
                continue
            doses = torch.quantile(ref, torch.tensor(np.linspace(0.05, 0.95, 7), device='cuda', dtype=torch.float32))
            grid[j] = doses.cpu().numpy()
            limit = 2 * torch.minimum(tensors['raw_m'][n:, j], 1 - tensors['raw_m'][n:, j])
            for (k, dose) in enumerate(doses):
                assigned = dose.clamp(min=-limit, max=limit)
                curves[j, k] = held_change(j, assigned, mask)
                realized[j, k] = torch.where(mask, assigned, float('nan')).cpu().numpy()
            floor = torch.quantile(tensors['raw_o'][:n, j][valid_t[:n, j]], 0.05)
            for (k, dose) in enumerate([0.025, 0.05, 0.1]):
                original = tensors['raw_o'][n:, j]
                lower = torch.minimum(original, torch.maximum(original - dose, floor)).clamp_min(0)
                planning[j, k] = held_change(j, tensors['raw_s'][n:, j] - lower, mask, (tensors['raw_s'][n:, j] + lower) / 2)
        graph = np.empty((4, 2, h), np.float32)
        graph_grad = np.empty((4, 2, h, 2 * dims), np.float32)
        width = model.fusion[-1].out_features
        assert model.correct[0].in_features == 5 * width + st.shape[1] + x.shape[1]
        for rel in range(4):
            for (k, strength) in enumerate([0.5, 0.0]):
                message = slice(width * (rel + 1), width * (rel + 2))

                def attenuate(_module, inputs):
                    hidden = inputs[0].clone()
                    hidden[:, message] *= strength
                    return (hidden,)
                hook = model.correct.register_forward_pre_hook(attenuate)
                try:
                    with torch.no_grad():
                        graph[rel, k] = (evaluate(x)[0] - base).cpu().numpy()
                    graph_grad[rel, k] = (gradients() - grad).cpu().numpy()
                finally:
                    hook.remove()
                if (~receives[rel]).any():
                    assert abs(graph[rel, k, ~receives[rel]]).max() < 1e-05
        base_all.append(base.cpu().numpy())
        beta_all.append(beta.cpu().numpy())
        grad_all.append(grad.cpu().numpy())
        fixed_all.append(fixed.detach().cpu().numpy())
        curves_all.append(curves)
        planning_all.append(planning)
        graph_all.append(graph)
        graph_grad_all.append(graph_grad)
        proof.append(dict(seed=seed, checkpoint_sha256=sha(checkpoint), replay_error_pp=replay, coefficient_replay_error=betaerr, gradient_finite_difference=finite_diff))
        del model, opt, predict, base, beta, grad, fixed, block, st, dist, anchor
        gc.collect()
        torch.cuda.empty_cache()
    arrays = dict(prediction=np.mean(base_all, axis=0), beta=np.mean(beta_all, axis=0), grad=np.mean(grad_all, axis=0), fixed=np.mean(fixed_all, axis=0), curves=np.mean(curves_all, axis=0), realized_D=realized, D_grid=grid, planning=np.mean(planning_all, axis=0), graph=np.mean(graph_all, axis=0), graph_grad=np.mean(graph_grad_all, axis=0), valid=valid[n:], pair_valid=raw['pair_valid'][n:], rank_active=active, ids=raw['ids'][n:], year=raw['years'][n:], receives=receives, raw_o=raw['raw_o'][n:], raw_s=raw['raw_s'][n:], raw_m=raw['raw_m'][n:], raw_d=raw['raw_d'][n:], seed_prediction=np.stack(base_all), seed_grad=np.stack(grad_all), seed_planning=np.stack(planning_all), seed_graph=np.stack(graph_all))
    assert np.max(abs(arrays['prediction'] - saved_pred.mean(0))) < 1e-05
    assert np.isfinite(arrays['prediction']).all() and np.isfinite(arrays['grad']).all()
    assert np.all(np.isnan(arrays['planning']) == np.broadcast_to(~arrays['valid'].T[:, None, :], arrays['planning'].shape))
    dest.mkdir(parents=True, exist_ok=True)
    temporary = dest / 'predictions.pending.npz'
    np.savez_compressed(temporary, **arrays)
    temporary.replace(dest / 'PREDICTIONS.npz')
    rec = dict(case=name, held_rows=h, dimensions=cfg['dimensions'], seed_replays=proof, new_health_fits=0, held_targets_opened=False, model_prediction_sha256=modelrec['prediction_sha256'], measurement_source_sha256=sha(mfile), input_sha256=spec['outer_sha256'], protocol_sha256=sha(HERE / 'FROZEN_EXPLANATION_PROTOCOL.json'), explanation_sha256=sha(dest / 'PREDICTIONS.npz'), seconds=time.perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(), all_model_parameters_cuda=True)
    write(done, rec)
    del data
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(dict(case=name, held=h, seconds=rec['seconds'], replay=max((p['replay_error_pp'] for p in proof)))), flush=True)
    return rec

def main():
    global HERE, MODEL, MEAS, BUNDLE, recovered, entry
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--model-root', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--cases', nargs='+')
    ap.add_argument('--admission', action='store_true')
    ap.add_argument('--register-only', action='store_true')
    args = ap.parse_args()
    BUNDLE = args.bundle
    HERE = args.output or BUNDLE / 'postprocess/inference'
    HERE.mkdir(parents=True, exist_ok=True)
    MODEL = args.model_root or BUNDLE / 'benchmark'
    MEAS = BUNDLE / 'inputs'
    sys.path.insert(0, str(BUNDLE))
    import benchmark as entry
    entry.configure(HERE / 'model_loader')
    recovered = entry.recovered
    (cfg, _) = protocol()
    if args.register_only:
        print(json.dumps(dict(status='registered', dimensions=8, cases=64, held_targets_opened=False)))
        return
    runtime = entry.shared.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.1)
    specs = [s for s in cfg['case_specs'] if not args.cases or s['case'] in args.cases]
    assert specs
    if args.admission:
        assert len(specs) == 1
    else:
        assert read(HERE / 'ADMISSION.json')['status'] == 'passed'
    lock = HERE / 'RUN.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        rows = []
        for spec in specs:
            rows.append(one_case(spec, cfg, args.admission))
            write(HERE / 'RUN_STATE.json', dict(status='running', PID=os.getpid(), cases=len(rows), last_case=spec['case'], new_health_fits=0))
        if args.admission:
            assert all((len(x['gradient_finite_difference']) == 8 for x in rows[0]['seed_replays']))
            write(HERE / 'ADMISSION.json', dict(status='passed', case=specs[0]['case'], runtime=runtime, protocol_sha256=sha(HERE / 'FROZEN_EXPLANATION_PROTOCOL.json'), checkpoint_replays=3, gradient_checks=24, maximum_replay_error=max((p['replay_error_pp'] for p in rows[0]['seed_replays'])), new_health_fits=0))
        allrows = [read(p) for p in sorted((HERE / 'inference').glob('C*/COMPLETE.json'))]
        if len(allrows) == 64:
            assert sum((x['held_rows'] for x in allrows)) == 42840
            write(HERE / 'ALL_EXPLANATIONS_COMPLETE.json', dict(status='complete', cases=allrows, held_instances=42840, model='MM', seeds=3, checkpoint_replays=192, protocol_sha256=sha(HERE / 'FROZEN_EXPLANATION_PROTOCOL.json'), new_health_fits=0, held_targets_opened=False, proxy_analysis=True, formal=False))
        write(HERE / 'RUN_STATE.json', dict(status='admission_complete' if args.admission else 'complete', PID=os.getpid(), cases=len(rows), new_health_fits=0))
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
