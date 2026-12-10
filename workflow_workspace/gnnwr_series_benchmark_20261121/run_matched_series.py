"""Actual author-network and MM training on frozen spatial development packs.

Selection reads TRAIN-inner targets only. Outer scoring is a separate command
after all planned predictions exist. CUDA failure stops; never falls back CPU.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from types import SimpleNamespace
import os, sys, json, time, hashlib, copy, io, contextlib, argparse, gc
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
import torch
import author_cuda_pilot as author
R = Path(__file__).resolve().parent
PARENT = R.parent / 'geo_reclassified_osd_same_year_20261118_r1'
sys.path.insert(0, str(PARENT / 'ridge_anchor_refinement'))
import run_cuda as old
AUTHOR_MODELS = author.MODELS
MM_MODELS = ['MM', 'MM_no_GTGNN', 'MM_no_GTNNWR', 'MM_no_D', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill']
CLASSICAL = ['OLS', 'Ridge', 'GWR', 'GTWR']
SEEDS = [20261121, 20261122, 20261123]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)

def freeze():
    specs = []
    for (name, contract, _) in old.kernels_and_packs():
        outer = old.PACK / (name + '_fit.npz')
        inner = old.PACK / (name + '_I1_fit.npz')
        assert sha(outer) == contract['sha256'] and sha(inner) == contract['inners'][0]['sha256']
        specs.append(dict(case=name, outer=str(outer), outer_sha256=sha(outer), inner=str(inner), inner_sha256=sha(inner)))
    config = dict(date='2026-11-21', case_count=64, case_specs=specs, author_models=AUTHOR_MODELS, mm_models=MM_MODELS, classical=CLASSICAL, seeds=SEEDS, max_epochs=384, min_epochs=64, patience_epochs=64, evaluation_interval=8, batch_size=128, author_recipes=[dict(lr=0.01, ols_start=False), dict(lr=0.05, ols_start=False), dict(lr=0.02, ols_start=True)], mm_recipes=[dict(lr=0.001, magnitude=0.025), dict(lr=0.002, magnitude=0.05), dict(lr=0.005, magnitude=0.1)], mm_anchor=dict(kernel=[0.5, 0.5], ridge_penalty=1.0), ridge_candidates=[0.01, 0.1, 1.0, 10.0, 100.0], gwr_gtwr_candidates=[[f, t] for t in [0.0, 0.5, 2.0, 8.0] for f in [0.25, 0.5, 0.9]], information='Author/classical: frozen x + train-standardized flattened context/video; MM: same x/context/video in original branches, plus declared graph structure.', inner_selection='Same first frozen geographic inner split (I1) for every method; min inner RMSE, then listed recipe order; final epoch frozen before outer fitting.', note='Previous inner I2/I3 remain unused in this new matched tuning protocol. No method uses original VAL/TEST. All 64 directions previously observed development, not independent final test.', target='Same-year frequent mental distress, percentage points', proxy_analysis=True, formal=False, author_source_sha256=sha(author.AUTHOR / 'src/model.py'), mm_source_sha256=sha(PARENT / 'nonlinear_refinement/worker.py'), preprocessing='Existing split-specific x/context, added train-only standardization for expanded baseline columns; no held-target preprocessing.', dropout='Native model-specific author settings, unchanged across its three recipes.', warm_start='Third author recipe starts final linear layer at weight zero/bias one: OLS prediction, same unmodified architecture. Native initializers retained in first two recipes.', stopping='Minimum 64 epochs; improvement >0.0001 pp, checked every 8 epochs; 64-epoch patience, cap 384; cap-active fits explicitly flagged.', score_release='No SCORING_LOCAL_ONLY files opened by this training worker.', code_sha256=sha(__file__))
    path = R / 'FROZEN_MATCHED_SERIES.json'
    if path.exists():
        previous = json.loads(path.read_bytes())
        if previous != config:
            assert {k: v for (k, v) in previous.items() if k != 'code_sha256'} == {k: v for (k, v) in config.items() if k != 'code_sha256'}, 'Scientific protocol changed; create an explicit new revision.'
            if list((R / 'runs').glob('**/COMPLETE.json')):
                revision = json.loads((R / 'SOFTWARE_REVISION_2.json').read_bytes())
                assert revision['old_code_sha256'] == previous['code_sha256'] and revision['new_code_sha256'] == config['code_sha256']
                assert revision['scientific_protocol_unchanged'] and revision['affected_models_had_no_completed_fit']
                config['code_sha256'] = previous['code_sha256']
            else:
                write(R / 'PRE_EXECUTION_SOFTWARE_AMENDMENT.json', dict(old_code_sha256=previous['code_sha256'], new_code_sha256=config['code_sha256'], reason='Checkpoint tensor metadata, classical traceability, and failure-safe worker admission fixes before any registered run completion.', outer_target_opened=False, scientific_protocol_unchanged=True))
                write(path, config)
    else:
        write(path, config)
    return config

def load(spec, which):
    file = Path(spec[which])
    assert sha(file) == spec[which + '_sha256']
    with np.load(file, allow_pickle=False) as a:
        n = int(a['n'])
        values = {k: a[k].copy() for k in a.files}
    assert 'y_fit' in values
    assert ('y_tune' in values) == (which == 'inner')
    x = values['x']
    extra = np.c_[values['context'].reshape(len(x), -1), values['covered'], values['video_rank']]
    mu = extra[:n].mean(0)
    sd = extra[:n].std(0)
    extra = (extra - mu) / np.where(sd > 1e-08, sd, 1)
    extra[:, sd <= 1e-08] = 0
    full = np.c_[x, extra].astype('float32')
    beta = np.linalg.lstsq(full[:n].astype('float64'), values['y_fit'].astype('float64') / 10, rcond=1e-08)[0]
    data = {k: torch.as_tensor(v, dtype=torch.float32, device='cuda') for (k, v) in values.items() if k not in ['n', 'relation_sizes', 'y_tune']}
    data['n'] = n
    data['relation_sizes'] = values['relation_sizes'].tolist()
    data['y_valid'] = values.get('y_tune')
    data['full_x'] = torch.tensor(full, device='cuda')
    data['beta'] = torch.tensor(beta, dtype=torch.float32, device='cuda')
    data['x'] = data['full_x']
    data['extra_mean'] = mu
    data['extra_sd'] = sd
    data['native_x'] = torch.tensor(values['x'], device='cuda')
    data['field_raw'] = values
    return data

def make_model(data, name, recipe, source, mm_source):
    if name in AUTHOR_MODELS:
        params = json.loads((author.AUTHOR / f'experiments/params_{name.lower()}_true.json').read_bytes())
        params.update(x=[f'x{i}' for i in range(data['full_x'].shape[1] - 1)], num_samples=data['n'])
        with contextlib.redirect_stdout(io.StringIO()):
            model = getattr(source, name)(SimpleNamespace(**params)).cuda()
        if recipe['ols_start']:
            final = next((m for m in reversed(list(model.modules())) if isinstance(m, torch.nn.Linear)))
            with torch.no_grad():
                final.weight.zero_()
                final.bias.fill_(1.0)
        fields = author.proximity(data, name)
        opt = torch.optim.Adagrad(model.parameters(), lr=recipe['lr'], weight_decay=0.001)

        def predict(ids):
            (weights, _) = model(*[v[ids] for v in fields])
            beta = weights * data['beta'] * 10
            return ((beta * data['full_x'][ids]).sum(1), beta)
        return (model, opt, predict)
    field = mm_source.VARIANTS.get(name, 'x')
    x = data['native_x'] if field == 'x' else data[field]
    raw = data['field_raw']
    block_data = {k: v for (k, v) in data.items() if isinstance(v, torch.Tensor)}
    block_data['x'] = x
    block_data['xyz'] = block_data['xyz'].double()
    prep = old.prepare((block_data, data['n'], data['relation_sizes']), 'x', (0.5, 0.5), 1.0, mm_source)
    (st, dist, anchor) = prep
    v = torch.cat((data['covered'][:, None], data['video_rank']), dim=1)
    if name in ['MM_no_video', 'MM_video_coverage_only']:
        v = torch.zeros_like(v)
        if name == 'MM_video_coverage_only':
            v[:, 0] = data['covered']
    model = mm_source.Regression(data['n'], x.shape[1], data['context'].shape[1], name).cuda()
    model.magnitude = recipe['magnitude']
    opt = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=0.01)
    args = (x, dist, st, data['context'], v, data['pairs'], data['relation_sizes'], data['n'], anchor)

    def predict(ids):
        if isinstance(ids, str) and ids == 'fit':
            return model.output(*args, fit=True)
        (yp, beta) = model.output(*args, fit=False)
        return (yp[ids], beta[ids])
    return (model, opt, predict)

def train(data, name, recipe, epochs, source, mm_source, seed, tuning):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    (model, opt, predict) = make_model(data, name, recipe, source, mm_source)
    n = data['n']
    logs = []
    best = float('inf')
    best_epoch = 0
    best_state = None
    checked = False
    generator = torch.Generator().manual_seed(seed)
    start = time.perf_counter()

    def evaluate():
        model.eval()
        pred = []
        coeff = []
        with torch.no_grad():
            for begin in range(n, len(data['full_x']), 256):
                (yp, beta) = predict(slice(begin, begin + 256))
                pred.append(yp.cpu().numpy())
                coeff.append(beta.cpu().numpy())
        return (np.concatenate(pred), np.concatenate(coeff))
    if tuning:
        (initial, _) = evaluate()
        best = float(np.sqrt(np.mean((initial - data['y_valid']) ** 2)))
        best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0
        if name in MM_MODELS:
            batches = ['fit']
        else:
            batches = [torch.tensor(a, device='cuda') for a in np.array_split(torch.randperm(n, generator=generator).numpy(), max(1, int(np.ceil(n / 128))))]
        for ids in batches:
            opt.zero_grad(set_to_none=True)
            (yp, _) = predict(ids)
            y = data['y_fit'] if isinstance(ids, str) else data['y_fit'][ids]
            loss = ((yp - y) / 10).square().mean()
            assert loss.is_cuda and torch.isfinite(loss)
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert all((p.is_cuda for p in model.parameters())) and grads and all((g.is_cuda and g.isfinite().all() for g in grads))
            checked = True
            opt.step()
            loss_sum += float(loss.detach()) * (n if isinstance(ids, str) else len(ids))
        if tuning and (epoch % 8 == 0 or epoch == epochs):
            (yp, _) = evaluate()
            rmse = float(np.sqrt(np.mean((yp - data['y_valid']) ** 2)))
            assert np.isfinite(rmse)
            logs.append(dict(epoch=epoch, train_mse_scaled=loss_sum / n, inner_rmse_pp=rmse))
            if rmse < best - 0.0001:
                best = rmse
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
            if epoch >= 64 and epoch - best_epoch >= 64:
                break
    if tuning:
        model.load_state_dict(best_state)
    (yp, beta) = evaluate()
    torch.cuda.synchronize()
    state = {k: v.detach().cpu() for (k, v) in model.state_dict().items()}
    result = dict(seed=seed, epochs_run=epoch if epochs else 0, best_epoch=best_epoch if tuning else epochs, best_inner_rmse=best if tuning else None, seconds=time.perf_counter() - start, logs=logs, peak_allocated_bytes=torch.cuda.max_memory_allocated(), all_training_devices_cuda=checked, cap_active=bool(tuning and epoch == epochs and (best_epoch > epochs - 64)), recipe=recipe)
    del model, opt, predict
    gc.collect()
    torch.cuda.empty_cache()
    return (result, yp, beta, state)

def classical(data, name, selected=None):
    x = data['full_x']
    n = data['n']
    y = data['y_fit']
    xf = x[:n].double()
    yf = y.double()
    query = x[n:].double()
    if name in ['OLS', 'Ridge']:
        lambdas = [0.0] if name == 'OLS' else [selected['lambda']] if selected else [0.01, 0.1, 1.0, 10.0, 100.0]
        pred = []
        for penalty in lambdas:
            if penalty == 0:
                beta = torch.linalg.pinv(xf, rtol=1e-08) @ yf
            else:
                eye = torch.eye(xf.shape[1], device='cuda', dtype=torch.float64)
                eye[0, 0] = 0
                beta = torch.linalg.solve(xf.T @ xf + penalty * eye, xf.T @ yf)
            pred.append((query @ beta).cpu().numpy())
        if selected:
            index = 0
        else:
            index = int(np.argmin([np.mean((v - data['y_valid']) ** 2) for v in pred]))
        result = dict(**{'lambda': lambdas[index]})
        if selected is None:
            result.update(candidates=lambdas, inner_rmse=[float(np.sqrt(np.mean((v - data['y_valid']) ** 2))) for v in pred])
        return (pred[index], result)
    keys = [tuple(selected['kernel'])] if selected else [(f, t) for t in ([0.0] if name == 'GWR' else [0.0, 0.5, 2.0, 8.0]) for f in [0.25, 0.5, 0.9]]
    space = torch.cdist(data['xyz'][n:, :2], data['xyz'][:n, :2]).double() / 1000
    dt = abs(data['xyz'][n:, 2:3] - data['xyz'][:n, 2]).double()
    psize = xf.shape[1]
    mom = torch.cat(((xf[:, :, None] * xf[:, None, :]).reshape(n, -1), xf * yf[:, None]), dim=1)
    pred = []
    for (f, t) in keys:
        dist = torch.hypot(space, t * dt)
        k = min(n, max(psize + 2, int(np.ceil(n * f))))
        bw = dist.kthvalue(k, dim=1).values.clamp_min(1e-06)
        pieces = []
        for begin in range(0, len(query), 24):
            sl = slice(begin, begin + 24)
            w = torch.exp(-0.5 * (dist[sl] / bw[sl, None]).square())
            z = w @ mom
            gram = z[:, :psize * psize].reshape(-1, psize, psize)
            rhs = z[:, psize * psize:]
            (eig, v) = torch.linalg.eigh(gram)
            keep = eig > eig[:, -1:] * 1e-09
            inv = torch.where(keep, eig.reciprocal(), 0.0)
            beta = (v @ (inv[..., None] * (v.mT @ rhs[..., None]))).squeeze(-1)
            pieces.append((query[sl] * beta).sum(1).cpu().numpy())
        pred.append(np.concatenate(pieces))
    index = 0 if selected else int(np.argmin([np.mean((v - data['y_valid']) ** 2) for v in pred]))
    result = dict(kernel=list(keys[index]))
    if selected is None:
        result.update(candidates=[list(v) for v in keys], inner_rmse=[float(np.sqrt(np.mean((v - data['y_valid']) ** 2))) for v in pred])
    return (pred[index], result)

def run_case(spec, config, source, mm_source):
    name = spec['case']
    folder = R / 'runs' / name
    folder.mkdir(parents=True, exist_ok=True)
    inner = None
    outer = None
    for model_name in [*CLASSICAL, *AUTHOR_MODELS, *MM_MODELS]:
        dest = folder / model_name
        dest.mkdir(exist_ok=True)
        done = dest / 'COMPLETE.json'
        if done.exists():
            receipt = json.loads(done.read_bytes())
            assert sha(dest / 'PREDICTIONS.npz') == receipt['prediction_sha256']
            continue
        if inner is None:
            inner = load(spec, 'inner')
        if outer is None:
            outer = load(spec, 'outer')
        if model_name in CLASSICAL:
            classical_start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            (_, selection) = classical(inner, model_name)
            write(dest / 'SEALED_SELECTION.json', dict(inner_only=True, selection=selection))
            (pred, selection) = classical(outer, model_name, selection)
            arrays = dict(predictions=np.repeat(pred[None, :], len(SEEDS), axis=0))
            np.savez_compressed(dest / 'PREDICTIONS.npz', **arrays)
            write(done, dict(model=model_name, case=name, deterministic=True, fitting_stages=2, new_neural_fits=0, seconds=time.perf_counter() - classical_start, peak_allocated_bytes=torch.cuda.max_memory_allocated(), prediction_sha256=sha(dest / 'PREDICTIONS.npz'), outer_target_opened=False))
        else:
            recipes = config['author_recipes'] if model_name in AUTHOR_MODELS else config['mm_recipes']
            records = []
            for (j, recipe) in enumerate(recipes):
                (result, _, _, _) = train(inner, model_name, recipe, config['max_epochs'], source, mm_source, SEEDS[0], True)
                records.append(result)
                write(dest / 'INNER_LEARNING_CURVES.json', records)
            index = int(np.argmin([z['best_inner_rmse'] for z in records]))
            selection = dict(recipe_index=index, recipe=recipes[index], epochs=records[index]['best_epoch'], inner_only=True, inner_input_sha256=spec['inner_sha256'])
            write(dest / 'SEALED_SELECTION.json', selection)
            predictions = []
            coefficients = []
            final = []
            for seed in SEEDS:
                (result, yp, beta, state) = train(outer, model_name, selection['recipe'], selection['epochs'], source, mm_source, seed, False)
                predictions.append(yp)
                coefficients.append(beta)
                checkpoint = dest / f'CHECKPOINT_{seed}.pt'
                torch.save(dict(state_dict=state, recipe=selection['recipe'], epochs=selection['epochs'], model=model_name, case=name, outer_input_sha256=spec['outer_sha256'], extra_mean=torch.tensor(outer['extra_mean']), extra_sd=torch.tensor(outer['extra_sd'])), checkpoint)
                result['checkpoint_sha256'] = sha(checkpoint)
                final.append(result)
            np.savez_compressed(dest / 'PREDICTIONS.npz', predictions=np.stack(predictions), coefficients=np.stack(coefficients))
            write(done, dict(model=model_name, case=name, tuning=records, selected=selection, refits=final, prediction_sha256=sha(dest / 'PREDICTIONS.npz'), outer_target_opened=False, planned_seeds=SEEDS))
        print(json.dumps(dict(case=name, model=model_name, status='predictions_and_receipt_complete', outer_target_opened=False)), flush=True)
        write(R / 'RUN_STATE.json', dict(pid=os.getpid(), last_case=name, last_model=model_name, status='running', updated_epoch=time.time()))
    del inner, outer
    gc.collect()
    torch.cuda.empty_cache()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['freeze', 'run'])
    parser.add_argument('--limit-cases', type=int)
    args = parser.parse_args()
    config = freeze()
    if args.mode == 'freeze':
        print('Frozen full 64-direction series; no targets scored.')
        return
    lock = R / 'RUN.lock'
    with lock.open('x', encoding='utf8') as f:
        f.write(str(os.getpid()))
    try:
        modes = author.admission()
        source = author.authors()
        mm_source = old.original_worker()
        write(R / 'CUDA_RUNTIME.json', modes)
        specs = config['case_specs'] if args.limit_cases is None else config['case_specs'][:args.limit_cases]
        for spec in specs:
            run_case(spec, config, source, mm_source)
        write(R / 'RUN_STATE.json', dict(pid=os.getpid(), status='complete' if len(specs) == 64 else 'bounded_subset_complete', cases=len(specs), outer_target_opened=False))
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
