"""Bounded TRAIN-inner CUDA admission of the four author-defined networks.

No original VAL/TEST or outer held target is opened. Outputs are engineering
and inner-development diagnostics, not the complete series benchmark.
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
import os, json, hashlib, importlib.util, time, argparse, warnings
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
import torch
R = Path(__file__).resolve().parent
AUTHOR = Path(_release_path('EXTERNAL_ASSET_ROOT', 'code and data'))
PACK = R.parent / 'geo_reclassified_osd_same_year_20261118_r1/nested_refinement/FIT_INPUT_LOCAL_ONLY'
MODELS = ['GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def authors():
    receipt = json.loads((R / 'AUTHOR_CODE_RECEIPT.json').read_bytes())
    file = AUTHOR / 'src/model.py'
    assert sha(file) == next((x['sha256'] for x in receipt if x['path'] == str(file)))
    spec = importlib.util.spec_from_file_location('feng_author_reference', file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def admission():
    assert torch.cuda.is_available(), 'CUDA required; no CPU fallback'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    t = torch.randn(32, 6, device='cuda', requires_grad=True)
    layer = torch.nn.Linear(6, 2, device='cuda')
    loss = layer(t).square().mean()
    loss.backward()
    assert loss.is_cuda and t.grad.is_cuda and all((p.is_cuda and p.grad.is_cuda for p in layer.parameters()))
    return dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, smoke_forward_backward=True, per_process_allocator_fraction=0.08, other_jobs_modified=False)

def pack(name, information='all'):
    file = PACK / (name + '_fit.npz')
    with np.load(file, allow_pickle=False) as a:
        assert 'y_fit' in a.files and 'y_tune' in a.files
        n = int(a['n'])
        x = a['x'].copy()
        xyz = a['xyz'].copy()
        yf = a['y_fit'].copy()
        yv = a['y_tune'].copy()
        if information == 'all':
            extra = np.c_[a['context'].reshape(len(x), -1), a['covered'], a['video_rank']]
            mu = extra[:n].mean(0)
            sd = extra[:n].std(0)
            extra = (extra - mu) / np.where(sd > 1e-08, sd, 1)
            extra[:, sd <= 1e-08] = 0
            x = np.c_[x, extra]
    assert np.isfinite(x).all() and np.isfinite(xyz).all()
    beta = np.linalg.lstsq(x[:n].astype('float64'), yf.astype('float64') / 10, rcond=1e-08)[0]
    return dict(x=torch.tensor(x, dtype=torch.float32, device='cuda'), xyz=torch.tensor(xyz, dtype=torch.float32, device='cuda'), y_fit=torch.tensor(yf / 10, dtype=torch.float32, device='cuda'), y_valid=yv, beta=torch.tensor(beta, dtype=torch.float32, device='cuda'), n=n, hash=sha(file), information=information)

def proximity(data, model, grid=(20, 30, 64)):
    xyz = data['xyz']
    n = data['n']
    fit = xyz[:n]
    if model in ['GNNWR', 'GTNNWR']:
        s = torch.cdist(xyz[:, :2], fit[:, :2])
        s /= s[:n].max().clamp_min(1)
        t = abs(xyz[:, 2:3] - fit[:, 2])
        t /= t[:n].max().clamp_min(1)
    else:
        (nx, ny, nt) = grid
        x = torch.linspace(fit[:, 0].min(), fit[:, 0].max(), nx, device='cuda')
        y = torch.linspace(fit[:, 1].min(), fit[:, 1].max(), ny, device='cuda')
        centers = torch.stack(torch.meshgrid(x, y, indexing='ij'), dim=-1).reshape(-1, 2)
        s = torch.cdist(xyz[:, :2], centers).reshape(len(xyz), ny, nx)
        s /= s[:n].max().clamp_min(1)
        timeline = torch.linspace(fit[:, 2].min(), fit[:, 2].max(), nt, device='cuda')
        t = abs(xyz[:, 2:3] - timeline)
        t /= t[:n].max().clamp_min(1)
    return (s, t) if model in ['GTNNWR', 'GTCNNWR'] else (s,)

def fit(data, name, source, epochs, lr, seed=20261121, batch=128):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    params = json.loads((AUTHOR / f'experiments/params_{name.lower()}_true.json').read_bytes())
    params.update(x=[f'feature_{i}' for i in range(data['x'].shape[1] - 1)], num_samples=data['n'])
    model = getattr(source, name)(SimpleNamespace(**params)).cuda()
    optimizer = torch.optim.Adagrad(model.parameters(), lr=lr, weight_decay=0.001)
    fields = proximity(data, name)
    n = data['n']
    logs = []
    begin = time.perf_counter()
    peak = 0
    checked = False
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n, generator=generator).numpy()
        loss_sum = 0
        batches = np.array_split(order, max(1, int(np.ceil(n / batch))))
        for ids in batches:
            ii = torch.tensor(ids, device='cuda')
            optimizer.zero_grad(set_to_none=True)
            (weights, _) = model(*[v[ii] for v in fields])
            pred = (weights * data['beta'] * data['x'][ii]).sum(1)
            loss = (pred - data['y_fit'][ii]).square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            if not checked:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                assert all((p.is_cuda for p in model.parameters())) and grads and all((g.is_cuda and g.isfinite().all() for g in grads))
                assert loss.is_cuda and all((v.is_cuda for v in fields)) and data['x'].is_cuda and data['y_fit'].is_cuda
                checked = True
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ids)
        model.eval()
        parts = []
        with torch.no_grad():
            for start in range(n, len(data['x']), batch):
                sl = slice(start, start + batch)
                (weights, _) = model(*[v[sl] for v in fields])
                parts.append((weights * data['beta'] * data['x'][sl]).sum(1).cpu().numpy() * 10)
        pred = np.concatenate(parts)
        rmse = float(np.sqrt(np.mean((pred - data['y_valid']) ** 2)))
        logs.append(dict(epoch=epoch + 1, train_mse_scaled=loss_sum / n, inner_rmse_pp=rmse))
        assert np.isfinite(rmse)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    peak = torch.cuda.max_memory_allocated()
    result = dict(model=name, epochs=epochs, lr=lr, seed=seed, n_fit=n, n_inner_valid=len(data['y_valid']), seconds=elapsed, records_per_second=epochs * n / elapsed, allocator_peak_bytes=peak, all_devices_verified=checked, parameters=sum((p.numel() for p in model.parameters())), logs=logs, original_author_class=True, author_source_sha256=sha(AUTHOR / 'src/model.py'), input_sha256=data['hash'], prediction_formula='sum_j x_j * beta_OLS_j * neural_weight_j; training-only OLS, fitted y/10, reported in original pp', convergence_established=False, outer_target_opened=False, formal_comparison=False)
    del optimizer, model, fields
    torch.cuda.empty_cache()
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--pack', default='C01_I1')
    args = parser.parse_args()
    dest = R / 'cuda_admission'
    dest.mkdir(exist_ok=True)
    config = dict(pack=args.pack, epochs=args.epochs, lr=args.lr, models=MODELS, seed=20261121, input_information='all', purpose='TRAIN-inner resource and convergence admission; not final benchmark', author_sha256=sha(AUTHOR / 'src/model.py'))
    plan = dest / 'CONFIG.json'
    if plan.exists():
        assert json.loads(plan.read_bytes()) == config
    else:
        plan.write_text(json.dumps(config, indent=2), encoding='utf8')
    modes = admission()
    (dest / 'CUDA_ADMISSION.json').write_text(json.dumps(modes, indent=2), encoding='utf8')
    source = authors()
    data = pack(args.pack)
    for name in MODELS:
        result = fit(data, name, source, args.epochs, args.lr)
        (dest / (name + '.json')).write_text(json.dumps(result, indent=2), encoding='utf8')
        print(json.dumps({k: result[k] for k in ['model', 'n_fit', 'n_inner_valid', 'seconds', 'allocator_peak_bytes', 'parameters', 'all_devices_verified']}), flush=True)
    print('TRAIN-inner author-network admission complete; no outer target scored.', flush=True)
if __name__ == '__main__':
    main()
