"""Conditional numeric-branch IG of frozen MM checkpoints; no fitting or Y selection."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import os
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '1'
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', MKL_THREADING_LAYER='SEQUENTIAL')
from pathlib import Path
import argparse, gc, hashlib, json, sys, time, subprocess
import torch
import numpy as np
R = Path(__file__).resolve().parents[1]
OUT = R / 'postprocess/numeric_ig_20261127'
OUT.mkdir(exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())

def write(p, value):
    q = p.with_suffix('.pending')
    q.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    q.replace(p)
SES = ['Older adults', 'Children', 'Education', 'Black share', 'Transit use', 'Walking commute', 'Rent burden', 'Hispanic share', 'Income', 'Male share', 'Population', 'Poverty', 'Unemployment']
DOM = ['Natural space', 'Urban form', 'Walkability', 'Safety', 'Vitality', 'Heat', 'Air quality', 'Traffic']
FEATURES = [dict(name=s, group='Community', field=f'ses_{j}') for (j, s) in enumerate(SES)] + [dict(name=s, group=g, field=f'{kind}_{d}') for (kind, g) in [('M', 'Shared level'), ('D', 'Perception gap')] for (d, s) in zip(['D1', 'D2', 'D3', 'D4', 'D6', 'D7', 'D8', 'D10'], DOM)]

class Budget:

    def __init__(self):
        self.seconds = 0.0
        self.cooldown = 0.0

    def __enter__(self):
        self.a = torch.cuda.Event(enable_timing=True)
        self.b = torch.cuda.Event(enable_timing=True)
        self.a.record()
        return self

    def __exit__(self, *args):
        self.b.record()
        self.b.synchronize()
        s = self.a.elapsed_time(self.b) / 1000
        pause = s * (1 / 0.15 - 1)
        time.sleep(pause)
        self.seconds += s
        self.cooldown += pause

def register():
    cfg = read(R / 'FROZEN_MATCHED_SERIES.json')
    protocol = dict(date='2026-11-27', scientific_question='Which recorded numeric features contribute to frozen mental-distress predictions, and how does their contribution vary across reference years?', model='MM', cases=64, seeds=cfg['seeds'], checkpoint_count=192, features=FEATURES, primary_quantity='Mean absolute integrated-gradient contribution in percentage points; per-year normalized shares retained. Radial display may normalize the largest contribution to100, explicitly labelled.', attribution_scope='Conditional numeric branch only: 13community controls,8shared levels,8perception gaps. Source contexts,video,relations,geometry,factual fitted ridge anchor,year/intercept/support flags held fixed. Not SHAP and not causal effects.', baseline='Each direction fitting-side mean in its actual standardized numeric design; unsupported/inactive environmental cells held factual and omitted from that feature denominator. Straight path jointly changes supported29numeric fields. Fit rows unchanged.', estimand='Absolute value of the three-seed ensemble IG, averaged across supported held direction instances by year. Overlapping direction instances are descriptive repeated evaluations, not independent residents.', integration='Gauss-Legendre32nodes;64then128only if completeness error exceeds0.0005pp. First direction also compares16versus32nodes. No model or measurement selection.', checks=dict(factual_replay_pp=1e-05, full_vs_cached_forward_pp=1e-05, full_vs_cached_gradient=0.0001, completeness_pp=0.0005), uncertainty='No confidence interval manufactured; source preserves directions,seeds,support and quadrature errors.', outcome_access='Loader reads only frozen fitting targets to reconstruct existing ridge anchor; held targets not opened.', health_refits=0, new_model_training=0, original_VAL_TEST_unchanged=True, protocol_sha256=sha(R / 'FROZEN_MATCHED_SERIES.json'), results_sha256=sha(R / 'benchmark/scored/RESULTS.json'), worker_sha256=sha(__file__), resource=dict(backend='RTX5070Ti CUDA', CPU_threads=1, allocator_fraction=0.1, CUDA_duty_cap=0.15, other_owner='urban_environment_entrepreneurship research_v44_robust_loss', other_owner_PID_observed=39928, other_owner_allocator_fraction=0.1, other_owner_CUDA_duty_cap=0.2, foreign_processes_modified=False, A800_read_only_probe='Pinned Schannel bridge failed; no A800 task submitted'), proxy_analysis=True, formal=False)
    p = OUT / 'PROTOCOL.json'
    if p.exists():
        old = read(p)
        if old != protocol:
            assert not list(OUT.glob('C*/COMPLETE.json')) and (not (OUT / 'RUN.lock').exists())
            assert {k: v for (k, v) in old.items() if k != 'worker_sha256'} == {k: v for (k, v) in protocol.items() if k != 'worker_sha256'}
            with (OUT / 'PRE_EXECUTION_SOFTWARE_AMENDMENTS.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(dict(previous_protocol=old, new_worker_sha256=sha(__file__), reason='Before first attribution: use one sequential MKL/OpenMP runtime and import torch before NumPy; no KMP duplicate bypass; no checkpoint or scientific change.')) + '\n')
            write(p, protocol)
    else:
        write(p, protocol)
    return cfg

def one(spec, cfg, entry, budget, admission=False):
    dest = OUT / spec['case']
    dest.mkdir(exist_ok=True)
    done = dest / 'COMPLETE.json'
    if done.exists():
        z = read(done)
        assert z['protocol_sha256'] == sha(OUT / 'PROTOCOL.json') and z['array_sha256'] == sha(dest / 'ATTRIBUTIONS.npz')
        return z
    start = time.perf_counter()
    recov = entry.recovered
    w = recov.w
    with budget:
        data = recov.load(entry.mapped(spec), 'outer')
    x = data['native_x']
    n = data['n']
    p = x.shape[1]
    mrec = read(R / 'inputs' / spec['case'] / 'COMPLETE.json')
    prefix = mrec['control_prefix']
    assert prefix in [15, 21] and p == prefix + 29
    columns = np.r_[np.arange(prefix - 13, prefix), np.arange(prefix, prefix + 16)]
    assert len(columns) == 29
    rawpath = R / 'inputs' / spec['case'] / 'MEASUREMENT_SOURCE.npz'
    assert sha(rawpath) == mrec['measurement_source_sha256']
    with np.load(rawpath, allow_pickle=False) as pack:
        raw = {k: pack[k].copy() for k in ['ids', 'years', 'pair_valid', 'raw_m', 'raw_d']}
    active = np.isfinite(raw['raw_m'][:n]).sum(0) > 1
    for field in ['raw_m', 'raw_d']:
        centered = np.where(np.isfinite(raw[field][:n]), raw[field][:n] - np.nanmean(raw[field][:n], axis=0), 0.0)
        active &= centered.std(0) > 1e-08
    support = raw['pair_valid'][n:] & active[None, :]
    eligible = np.column_stack([np.ones((len(x) - n, 13), bool), support, support])
    baseline = x[n:].detach().clone()
    ci = torch.tensor(columns, device='cuda')
    mask = torch.tensor(eligible, device='cuda')
    means = x[:n, ci].mean(0)
    baseline[:, ci] = torch.where(mask, means[None, :], baseline[:, ci])
    delta = x[n:, ci] - baseline[:, ci]
    folder = R / 'benchmark/runs' / spec['case'] / 'MM'
    m = read(folder / 'COMPLETE.json')
    assert sha(folder / 'PREDICTIONS.npz') == m['prediction_sha256']
    with np.load(folder / 'PREDICTIONS.npz', allow_pickle=False) as pack:
        saved = pack['predictions'].copy()
    source = w.author.authors()
    mm = w.old.original_worker()
    igseeds = []
    proof = []
    basepred = []
    factualpred = []
    for (k, seed) in enumerate(cfg['seeds']):
        check = folder / f'CHECKPOINT_{seed}.pt'
        assert sha(check) == m['refits'][k]['checkpoint_sha256']
        with budget:
            (model, opt, predict) = recov.make_model(data, 'MM', m['selected']['recipe'], source, mm)
            model.load_state_dict(torch.load(check, map_location='cpu', weights_only=True)['state_dict'])
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            assert all((v.is_cuda for v in model.parameters()))
            block = {key: v for (key, v) in data.items() if isinstance(v, torch.Tensor)}
            block['x'] = x
            block['xyz'] = block['xyz'].double()
            (st, dist, anchor) = w.old.prepare((block, n, data['relation_sizes']), 'x', (0.5, 0.5), 1.0, mm)
            captured = []
            hook = model.correct.register_forward_pre_hook(lambda _module, inputs: captured.append(inputs[0].detach()))
            with torch.no_grad():
                (yp, beta) = model.output(x, dist, st, data['context'], data['video_auxiliary'], data['pairs'], data['relation_sizes'], n, anchor, fit=False)
            hook.remove()
            h = captured[0][n:]
            assert torch.equal(h[:, -p:], x[n:])
            replay = float((yp[n:] - torch.tensor(saved[k], device='cuda')).abs().max())
            assert replay < 1e-05
            with torch.no_grad():
                coef0 = beta[n:] - model.magnitude * model.correct(h).tanh()

            def fast(v):
                coef = coef0 + model.magnitude * model.correct(torch.cat([h[:, :-p], v], dim=1)).tanh()
                return (v * coef).sum(1)
            with torch.no_grad():
                actual = fast(x[n:])
                bp = fast(baseline)
            cacheerr = float((actual - yp[n:]).abs().max())
            assert cacheerr < 1e-05
            graderr = None
            if admission:
                leaf = x.detach().clone().requires_grad_(True)
                full = model.output(leaf, dist, st, data['context'], data['video_auxiliary'], data['pairs'], data['relation_sizes'], n, anchor, fit=False)[0][n:]
                gf = torch.autograd.grad(full.sum(), leaf)[0][n:]
                local = x[n:].detach().clone().requires_grad_(True)
                gl = torch.autograd.grad(fast(local).sum(), local)[0]
                graderr = float((gf - gl).abs().max())
                assert graderr < 0.0001
            del yp, beta, dist, st, anchor, block, captured

        def integrate(nodes):
            (grid, weights) = np.polynomial.legendre.leggauss(nodes)
            total = torch.zeros_like(delta, dtype=torch.float64)
            for (alpha, weight) in zip((grid + 1) / 2, weights / 2):
                with budget:
                    leaf = baseline.detach().clone()
                    leaf[:, ci] += float(alpha) * delta
                    leaf.requires_grad_(True)
                    result = fast(leaf)
                    gradient = torch.autograd.grad(result.sum(), leaf)[0][:, ci]
                    assert gradient.is_cuda and torch.isfinite(gradient).all()
                    total += float(weight) * gradient.double()
            return delta.double() * total
        ig = integrate(32)
        error = float((ig.sum(1) - (actual - bp).double()).abs().max())
        nodes = 32
        compare = None
        if admission:
            coarse = integrate(16)
            compare = float((coarse - ig).abs().max())
            del coarse
        for finer in [64, 128]:
            if error <= 0.0005:
                break
            ig = integrate(finer)
            nodes = finer
            error = float((ig.sum(1) - (actual - bp).double()).abs().max())
        assert error <= 0.0005, (spec['case'], seed, error, 'quadrature did not converge')
        igseeds.append(ig.detach().cpu().numpy())
        basepred.append(bp.cpu().numpy())
        factualpred.append(actual.cpu().numpy())
        proof.append(dict(seed=seed, checkpoint_sha256=sha(check), replay_pp=replay, cached_forward_pp=cacheerr, cached_gradient_error=graderr, nodes=nodes, completeness_pp=error, IG16_vs32_max_feature_pp=compare))
        del model, opt, predict, h, coef0, actual, bp, ig
        gc.collect()
        torch.cuda.empty_cache()
    dest.mkdir(exist_ok=True)
    tmp = dest / 'ATTRIBUTIONS.pending.npz'
    np.savez_compressed(tmp, ig=np.mean(igseeds, axis=0), seed_ig=np.stack(igseeds), ids=raw['ids'][n:], years=raw['years'][n:], support=eligible, feature_columns=columns, baseline_prediction=np.mean(basepred, axis=0), prediction=np.mean(factualpred, axis=0))
    tmp.replace(dest / 'ATTRIBUTIONS.npz')
    z = dict(case=spec['case'], held_rows=len(eligible), features=29, seeds=proof, seconds=time.perf_counter() - start, protocol_sha256=sha(OUT / 'PROTOCOL.json'), array_sha256=sha(dest / 'ATTRIBUTIONS.npz'), model_prediction_sha256=m['prediction_sha256'], peak_GPU_bytes=torch.cuda.max_memory_allocated(), training=0, held_targets_opened=False)
    write(done, z)
    del data, x, baseline, delta
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(dict(case=z['case'], seconds=z['seconds'], maximum_completeness_pp=max((q['completeness_pp'] for q in proof)))), flush=True)
    return z

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--admission', action='store_true')
    ap.add_argument('--register-only', action='store_true')
    args = ap.parse_args()
    cfg = register()
    if args.register_only:
        print('registered64cases ×3seeds ×29features; no training')
        return
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.1)
    sys.path.insert(0, str(R))
    import benchmark as entry
    entry.configure(OUT / 'loader')
    budget = Budget()
    lock = OUT / 'RUN.lock'
    if args.admission:
        cases = cfg['case_specs'][:1]
    else:
        assert read(OUT / 'ADMISSION.json')['status'] == 'passed'
        cases = cfg['case_specs']
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    try:
        runtime = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, PID=os.getpid(), entry=str(Path(__file__)), new_training=0)
        write(OUT / 'RUNTIME.json', runtime)
        for spec in cases:
            one(spec, cfg, entry, budget, args.admission)
            complete = [read(p) for p in sorted(OUT.glob('C*/COMPLETE.json'))]
            write(OUT / 'PROGRESS.json', dict(status='running', completed=len(complete), total=64, held_instances=sum((z['held_rows'] for z in complete)), CUDA_event_seconds=budget.seconds, cooldown_seconds=budget.cooldown, PID=os.getpid()))
        if args.admission:
            write(OUT / 'ADMISSION.json', dict(status='passed', case='C01', runtime=runtime, protocol_sha256=sha(OUT / 'PROTOCOL.json')))
        complete = [read(p) for p in sorted(OUT.glob('C*/COMPLETE.json'))]
        if len(complete) == 64:
            assert sum((z['held_rows'] for z in complete)) == 42840
            write(OUT / 'COMPLETE.json', dict(status='complete', cases=64, held_instances=42840, features=29, checkpoint_replays=192, records=complete, protocol_sha256=sha(OUT / 'PROTOCOL.json'), new_training=0, held_targets_opened=False))
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
