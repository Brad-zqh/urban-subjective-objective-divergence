"""Fit matched same-year models or execute inside the existing AIStation supervisor."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
STEPS = 24
NEURAL = ('GTNNWR', 'MM', 'MM_no_GTGNN', 'MM_no_GTNNWR', 'MM_no_D', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill')
KERNELS = [(f, r) for r in (0.0, 0.5, 2.0, 8.0) for f in (0.25, 0.5, 0.9)]
DEVICE = torch.device('cuda')

def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, device=DEVICE, dtype=dtype)

def digest(path):
    with path.open('rb') as stream:
        import hashlib
        result = hashlib.sha256()
        for chunk in iter(lambda : stream.read(2 ** 20), b''):
            result.update(chunk)
        return result.hexdigest()

def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)

def linear_anchor(x, y):
    return torch.linalg.lstsq(x.to(torch.float64), y.to(torch.float64), rcond=1e-08, driver='gelsd').solution

def distance(xyz, n):
    space = torch.cdist(xyz[:, :2], xyz[:n, :2]) / 1000
    time = (xyz[:, 2:3] - xyz[:n, 2]).abs()
    return (space, time)

def fit_kernel(xfit, y, xquery, space, time, keys):
    """Unpenalized Gaussian GWR/GTWR; discard numerically unidentifiable directions."""
    (n, p) = xfit.shape
    (xfit, y, xquery) = [z.double() for z in (xfit, y, xquery)]
    moments = torch.cat(((xfit[:, :, None] * xfit[:, None, :]).reshape(n, p * p), xfit * y[:, None]), dim=1)
    result = []
    for (frac, scale) in keys:
        sep = (space.square() + (scale * time).square()).sqrt()
        order = min(n, max(p + 2, int(np.ceil(n * frac))))
        bw = sep.kthvalue(order, dim=1).values.clamp_min(1e-06)
        weights = torch.exp(-0.5 * (sep / bw[:, None]).square()).double()
        all_moments = weights @ moments
        blocks = []
        for first in range(0, len(xquery), 96):
            sl = slice(first, first + 96)
            counts = all_moments[sl]
            gram = counts[:, :p * p].reshape(-1, p, p).contiguous()
            rhs = counts[:, p * p:, None]
            (eig, v) = torch.linalg.eigh(gram)
            keep = eig > eig[:, -1:] * 1e-09
            inv = torch.where(keep, eig.reciprocal(), 0.0)
            beta = (v @ (inv[..., None] * (v.mT @ rhs))).squeeze(-1)
            blocks.append((beta * xquery[sl]).sum(1))
        result.append(torch.cat(blocks))
    return torch.stack(result)

def classic(data, x, y, space, time, n, anchor):
    x = x.double()
    xyz = data['xyz'][:n, :2].double()
    c = xyz - xyz.mean(0)
    place = c @ torch.linalg.eigh(c.T @ c)[1][:, -1]
    cuts = torch.tensor_split(torch.argsort(place, stable=True), 3)
    check = []
    for (j, b) in enumerate(cuts):
        a = torch.cat([part for (i, part) in enumerate(cuts) if i != j])
        fit = fit_kernel(x[a], y[a], x[b], space[b][:, a], time[b][:, a], KERNELS)
        check.append((fit - y[b]).square().sum(1))
    sse = torch.stack(check).sum(0)
    gwr = int(sse[:3].argmin())
    gtwr = int(sse[3:].argmin()) + 3
    fits = fit_kernel(x[:n], y, x[n:], space[n:], time[n:], [KERNELS[gwr], KERNELS[gtwr]])
    return ({'OLS': x[n:] @ anchor, 'GWR': fits[0], 'GTWR': fits[1]}, [KERNELS[gwr], KERNELS[gtwr]])

class Regression(nn.Module):

    def __init__(self, n, p, channels, arm):
        super().__init__()
        self.arm = arm
        self.magnitude = 0.05
        self.proximity = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Dropout(0.1), nn.Linear(4, 1))
        self.weight = nn.Sequential(nn.Linear(n, 64), nn.BatchNorm1d(64), nn.PReLU(), nn.Dropout(0.1), nn.Linear(64, p))
        self.source_score = nn.Sequential(nn.Linear(1, 8), nn.GELU(), nn.Linear(8, 1))
        self.source_map = nn.Sequential(nn.Linear(10, 12), nn.GELU(), nn.Linear(12, 8))
        self.fusion = nn.Sequential(nn.Linear(channels * 9 + 11, 32), nn.GELU(), nn.Linear(32, 24))
        self.correct = nn.Sequential(nn.Linear(24 * 5 + 3 + p, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, p))
        for branch in (self.weight, self.correct):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def output(self, x, distances, st, context, video, pairs, rel_sizes, n, anchor, fit):
        q = n if fit else len(x)
        coef = anchor[:q] if anchor.ndim == 2 else anchor.expand(q, -1)
        if self.arm != 'MM_no_GTNNWR':
            ref = self.proximity(distances[:q].reshape(-1, 2)).reshape(q, n)
            logits = self.weight(ref)
            correction = self.magnitude * logits.tanh()
            coef = coef * (1 + correction)
        if self.arm != 'GTNNWR':
            gate = torch.sigmoid(self.source_score(context[:, :, 10:11])) * context[:, :, 11:12]
            local = torch.cat((self.source_map(context[:, :, :10]) * gate, gate), dim=2)
            z = self.fusion(torch.cat((local.flatten(1), video), dim=1))
            messages = []
            for relation in pairs.split(rel_sizes, dim=0):
                (dst, sender, strength) = (relation[:, 0].long(), relation[:, 1].long(), relation[:, 2:3])
                if self.arm == 'MM_no_GTGNN':
                    messages.append(torch.zeros_like(z))
                    continue
                num = z.new_zeros(z.shape).index_add_(0, dst, z[sender] * strength)
                den = z.new_zeros((len(z), 1)).index_add_(0, dst, strength)
                messages.append(num / den.clamp_min(1e-08))
            h = torch.cat((z, *messages, st, x), dim=1)
            coef = coef + self.magnitude * self.correct(h[:q]).tanh()
        return ((x[:q] * coef).sum(1), coef)

def smoke():
    assert torch.cuda.is_available()
    probe = torch.randn(48, 8, device=DEVICE, requires_grad=True)
    layer = nn.Linear(8, 2, device=DEVICE)
    out = layer(probe).square().mean()
    out.backward()
    assert all((p.is_cuda and p.grad.is_cuda and p.grad.isfinite().all().item() for p in layer.parameters()))
    assert out.is_cuda and probe.grad.is_cuda and probe.grad.isfinite().all().item()
    _ = torch.linalg.eigh(probe.T @ probe)
    return dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda, cuda_smoke_passed=True)
CANDIDATES = ((0, 0.0, 0.001), (2, 0.025, 0.001), (8, 0.05, 0.001), (24, 0.1, 0.0005))
VARIANTS = {'MM_no_D': 'x_no_d', 'MM_no_video': 'x_no_video', 'MM_video_coverage_only': 'x_coverage', 'MM_no_2020_fill': 'x_no_fill'}

def load(path, expected):
    assert digest(path) == expected
    with np.load(path, allow_pickle=False) as a:
        n = int(a['n'])
        rel = a['relation_sizes'].tolist()
        data = {k: tensor(a[k], torch.float64 if k in ('xyz', 'y_fit', 'y_tune') else torch.float32) for k in a.files if k not in ('n', 'relation_sizes', 'video_changed')}
    return (data, n, rel)

def coefficients(x, y, s, t, key, omit_own):
    (n, p) = (len(y), x.shape[1])
    (fit, query) = (x[:n].double(), x.double())
    (f, r) = key
    sep = torch.hypot(s, r * t)
    k = min(n, max(p + 2, int(np.ceil(n * f))))
    bandwidth = sep.kthvalue(k, dim=1).values.clamp_min(1e-06)
    w = torch.exp(-0.5 * (sep / bandwidth[:, None]).square()).double()
    if omit_own:
        w[torch.arange(n), torch.arange(n)] = 0
    moments = torch.cat(((fit[:, :, None] * fit[:, None, :]).reshape(n, p * p), fit * y[:, None]), dim=1)
    vals = w @ moments
    result = []
    for first in range(0, len(x), 96):
        z = vals[first:first + 96]
        (eig, v) = torch.linalg.eigh(z[:, :p * p].reshape(-1, p, p).contiguous())
        keep = eig > eig[:, -1:] * 1e-09
        inv = torch.where(keep, eig.reciprocal(), 0.0)
        result.append((v @ (inv[..., None] * (v.mT @ z[:, p * p:, None]))).squeeze(-1))
    return torch.cat(result).float()

def setup(block, x, key, gt_only=False):
    (data, n, rel) = block
    (s, t) = distance(data['xyz'], n)
    if gt_only:
        prior = linear_anchor(x[:n].cpu(), data['y_fit'].cpu()).to(DEVICE).float()
    else:
        prior = coefficients(x, data['y_fit'], s, t, key, True)
    st = data['xyz'].float()
    st = (st - st[:n].mean(0)) / st[:n].std(0, unbiased=False).clamp_min(1.0)
    dist = torch.stack((s / s[:n].std().clamp_min(1.0), t / t[:n].std().clamp_min(1.0)), dim=2).float()
    return (st, dist, prior)

def fit_one(block, arm, key, choice, seed, prepared=None):
    (data, n, rel) = block
    x = data[VARIANTS.get(arm, 'x')]
    (st, dist, anchor) = prepared or setup(block, x, key, arm == 'GTNNWR')
    v = torch.cat((data['covered'][:, None], data['video_rank']), dim=1)
    if arm in ('MM_no_video', 'MM_video_coverage_only'):
        v = torch.zeros_like(v)
        if arm == 'MM_video_coverage_only':
            v[:, 0] = data['covered']
    torch.manual_seed(seed)
    model = Regression(n, x.shape[1], data['context'].shape[1], arm).to(DEVICE)
    (steps, model.magnitude, lr) = CANDIDATES[choice]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    args = (x, dist, st, data['context'], v, data['pairs'], rel, n, anchor)
    (begin, end) = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    model.train()
    loss = torch.tensor(float('nan'), device=DEVICE)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = model.output(*args, fit=True)[0]
        loss = (prediction - data['y_fit'].float()).square().mean()
        loss.backward()
        if step == 0:
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            assert loss.is_cuda and all((p.is_cuda for p in model.parameters()))
            assert gradients and all((g.is_cuda and g.isfinite().all().item() for g in gradients))
        optimizer.step()
    model.eval()
    with torch.no_grad():
        (py, beta) = model.output(*args, fit=False)
    end.record()
    end.synchronize()
    assert py.isfinite().all().item()
    error = (py - (x * beta).sum(1)).abs().max().item()
    assert error == 0
    state = {k: v.detach().cpu() for (k, v) in model.state_dict().items()}
    return (py[n:], beta[n:], state, args, float(begin.elapsed_time(end)) / 1000)

def tune_kernel(inners, field):
    sums = []
    for (data, n, rel) in inners:
        x = data[field]
        (s, t) = distance(data['xyz'], n)
        pred = fit_kernel(x[:n], data['y_fit'], x[n:], s[n:], t[n:], KERNELS)
        sums.append((pred - data['y_tune']).square().sum(1))
    sums = torch.stack(sums).sum(0)
    return (KERNELS[int(sums.argmin())], KERNELS[int(sums[:3].argmin())])

def fit_case(spec, root):
    name = spec['case']
    sub = root / name
    sub.mkdir(exist_ok=True)
    if (sub / '_METRICS.json').exists():
        result = json.loads((sub / '_METRICS.json').read_bytes())
        assert result['input_sha256'] == spec['sha256']
        return result
    started = perf_counter()
    outer = load(Path(spec['path']), spec['sha256'])
    inners = [load(Path(item['path']), item['sha256']) for item in spec['inners']]
    (data, n, rel) = outer
    fields = tuple(dict.fromkeys(('x', *VARIANTS.values())))
    kernels = {}
    for field in fields:
        if field != 'x' and torch.equal(data[field], data['x']) and all((torch.equal(a[field], a['x']) for (a, _, _) in inners)):
            kernels[field] = kernels['x']
        else:
            kernels[field] = tune_kernel(inners, field)
    (s, t) = distance(data['xyz'], n)
    pred = {}
    anchor = linear_anchor(data['x'][:n].cpu(), data['y_fit'].cpu()).to(DEVICE)
    pred['OLS'] = data['x'][n:].double() @ anchor
    (kernel, gwr) = kernels['x']
    direct = fit_kernel(data['x'][:n], data['y_fit'], data['x'][n:], s[n:], t[n:], [gwr, kernel])
    (pred['GWR'], pred['GTWR']) = direct
    choices = {}
    states = {}
    costs = []
    full = None
    torch.cuda.reset_peak_memory_stats()
    for arm in NEURAL:
        key = kernels[VARIANTS.get(arm, 'x')][0]
        losses = np.zeros(len(CANDIDATES))
        elapsed = 0.0
        seed = 181100 + int(name[1:3])
        for (j, block) in enumerate(inners):
            (a, m, _) = block
            x = a[VARIANTS.get(arm, 'x')]
            prep = setup(block, x, key, arm == 'GTNNWR')
            for candidate in range(len(CANDIDATES)):
                (py, _, _, _, sec) = fit_one(block, arm, key, candidate, seed + j, prep)
                losses[candidate] += (py.double() - a['y_tune']).square().sum().item()
                elapsed += sec
        choice = int(losses.argmin())
        (py, beta, state, args, sec) = fit_one(outer, arm, key, choice, seed)
        pred[arm] = py
        states[arm] = state
        elapsed += sec
        choices[arm] = dict(selected=choice, steps=CANDIDATES[choice][0], magnitude=CANDIDATES[choice][1], inner_sse=losses.tolist(), kernel=key, cuda_seconds=elapsed)
        costs.append(elapsed)
        if arm == 'MM':
            pred['MM_beta'] = beta
            full = (args, py.clone(), choice)
    temp = sub / 'checkpoint.tmp'
    torch.save(states, temp)
    temp.replace(sub / 'CHECKPOINT.pt')
    (args, reference, choice) = full
    replay = Regression(n, data['x'].shape[1], data['context'].shape[1], 'MM').to(DEVICE).eval()
    replay.magnitude = CANDIDATES[choice][1]
    replay.load_state_dict(torch.load(sub / 'CHECKPOINT.pt', map_location='cpu', weights_only=True)['MM'])
    with torch.no_grad():
        repeated = replay.output(*args, fit=False)[0][n:]
    replay_error = (repeated - reference).abs().max().item()
    assert replay_error < 1e-06
    temp = sub / 'predictions.tmp.npz'
    np.savez_compressed(temp, **{k: v.detach().cpu().numpy() for (k, v) in pred.items()})
    temp.replace(sub / 'PREDICTIONS.npz')
    result = dict(case=name, input_sha256=spec['sha256'], choices=choices, seconds=perf_counter() - started, cuda_seconds=sum(costs), max_checkpoint_replay_error=replay_error, prediction_sha256=digest(sub / 'PREDICTIONS.npz'), checkpoint_sha256=digest(sub / 'CHECKPOINT.pt'), nested_fits=96, final_models=8, fit_count=104, peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
    save_json(sub / '_METRICS.json', result)
    print(name + ' completed nested selection', flush=True)
    return result

def main():
    cfg = json.loads(Path(sys.argv[1]).read_bytes())
    root = Path(sys.argv[1]).resolve().parent
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lock = root / 'RUN.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        s = smoke()
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg['GPU_budget_GiB'] * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
        save_json(root / 'START_NO_PRIVATE_DATA.json', s | dict(formal_task=cfg.get('formal_task'), pid=os.getpid()))
        with (root / 'GPU_SAMPLES_NO_PRIVATE_DATA.csv').open('w') as dest:
            sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,power.draw,memory.used', '--format=csv,noheader,nounits', '--loop-ms=250'], stdout=dest, stderr=subprocess.DEVNULL)
            try:
                rows = [fit_case(case, root) for case in cfg['cases']]
            finally:
                sampler.terminate()
                sampler.wait(timeout=5)
        save_json(root / 'COMPLETED_NO_PRIVATE_DATA.json', s | dict(cases=rows, fit_count=len(rows) * 104))
    except BaseException as e:
        import traceback
        save_json(root / 'FAILURE_NO_PRIVATE_DATA.json', dict(error=type(e).__name__, line=traceback.extract_tb(e.__traceback__)[-1].lineno))
        raise
    finally:
        lock.unlink()
if __name__ == '__main__':
    main()
