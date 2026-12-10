"""CUDA analytic GWR/GTWR and multiscale backfitting reference operators.

Kernel, CV/AICc and GAM update equations follow the supplied mgtwr code.
An explicit held-location multiscale operator uses fit-side final partial
responses, rather than the inherited single-bandwidth GTWR.predict method.
The registered search is discrete, not a claim of exact golden-section replay.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import math
import numpy as np, torch

def weights(xyz, query, key, kernel, fixed):
    (bw, tau) = key
    distance = torch.sqrt(torch.cdist(query[:, :2], xyz[:, :2]).square() + tau * (query[:, 2:3] - xyz[:, 2]).square())
    scale = torch.full((len(query),), float(bw), device='cuda', dtype=torch.float64) if fixed else distance.kthvalue(min(len(xyz), int(bw)), dim=1).values * 1.0000001
    assert bool((scale > 0).all())
    ratio = distance / scale[:, None]
    return torch.exp(-0.5 * ratio.square()) if kernel == 'gaussian' else torch.where(distance < scale[:, None], (1 - ratio.square()).square(), 0.0)

def objective(residual, influence, criterion):
    n = residual.shape[-1]
    rss = residual.square().sum(-1)
    trace = influence.sum(-1)
    if criterion == 'CV':
        denominator = 1 - influence
        score = (residual / denominator).square().mean(-1)
        score = torch.where((abs(denominator) <= 1e-10).any(-1), torch.inf, score)
    else:
        llf = -torch.log(rss) * n / 2 - (1 + math.log(math.pi / n * 2)) * n / 2
        score = -2 * llf + 2 * (trace + 1) + 2 * trace * (trace + 1) / (n - trace - 1)
        score = torch.where((n - trace - 1 <= 1e-08) | (rss <= 0), torch.inf, score)
    return torch.where(torch.isfinite(score), score, torch.inf)

def joint_fit(x, y, stack, criterion):
    moments = (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)
    gram = (stack @ moments).reshape(len(stack), len(x), x.shape[1], x.shape[1])
    rhs = stack @ (x * y[:, None])
    sol = torch.linalg.solve_ex(gram, rhs[..., None])
    beta = sol.result.squeeze(-1)
    prediction = (beta * x[None, :, :]).sum(-1)
    q = x[None, :, :, None].expand(len(stack), -1, -1, -1)
    leverage = torch.linalg.solve_ex(gram, q)
    influence = torch.diagonal(stack, dim1=1, dim2=2) * (x[None, :, :] * leverage.result.squeeze(-1)).sum(-1)
    scores = objective(y[None, :] - prediction, influence, criterion)
    invalid = (sol.info != 0).any(-1) | (leverage.info != 0).any(-1) | (~torch.isfinite(beta)).any(dim=(1, 2))
    scores = torch.where(invalid, torch.inf, scores)
    index = int(scores.argmin())
    assert bool(torch.isfinite(scores[index])), 'No finite nonsingular joint candidate.'
    return (beta[index], prediction[index], index, scores)

def univariate_fit(x, y, stack, criterion):
    denom = stack @ x.square()
    numerator = stack @ (x * y)
    beta = numerator / denom
    prediction = beta * x[None, :]
    influence = torch.diagonal(stack, dim1=1, dim2=2) * x.square()[None, :] / denom
    scores = objective(y[None, :] - prediction, influence, criterion)
    scores = torch.where((denom <= 1e-14).any(-1) | (~torch.isfinite(beta)).any(-1), torch.inf, scores)
    index = int(scores.argmin())
    assert bool(torch.isfinite(scores[index])), 'No finite univariate candidate.'
    return (beta[index], prediction[index], index)

def fit(x, y, stack, keys, criterion, multiscale, max_iterations=200, tolerance=1e-05):
    (beta, prediction, initial, scores) = joint_fit(x, y, stack, criterion)
    trace = []
    indices = np.full(x.shape[1], initial, dtype=int)
    if not multiscale:
        return dict(beta=beta, indices=indices, initial=initial, partial=None, logs=trace, converged=True, initial_candidate_scores=scores.cpu().numpy())
    old = x * beta
    error = y - prediction
    converged = False
    for iteration in range(1, max_iterations + 1):
        updated = torch.zeros_like(x)
        coefficients = torch.zeros_like(x)
        for j in range(x.shape[1]):
            partial = old[:, j] + error
            (coefficient, term, index) = univariate_fit(x[:, j], partial, stack, criterion)
            error = partial - term
            updated[:, j] = term
            coefficients[:, j] = coefficient
            indices[j] = index
        change = torch.sqrt((updated - old).square().sum() / len(x) / updated.sum(1).square().sum())
        assert bool(torch.isfinite(change))
        old = updated
        beta = coefficients
        trace.append(dict(iteration=iteration, soc=float(change), selected_keys=[list(keys[i]) for i in indices]))
        if float(change) < tolerance:
            converged = True
            break
    error = y - old.sum(1)
    partial = old + error[:, None]
    return dict(beta=beta, indices=indices.copy(), initial=initial, partial=partial, logs=trace, converged=converged, initial_candidate_scores=scores.cpu().numpy())

def predict(x, y, xyz, query_x, query_xyz, result, keys, kernel, fixed, multiscale):
    if not multiscale:
        w = weights(xyz, query_xyz, keys[result['initial']], kernel, fixed)
        moments = (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)
        gram = (w @ moments).reshape(len(query_x), x.shape[1], x.shape[1])
        rhs = w @ (x * y[:, None])
        sol = torch.linalg.solve_ex(gram, rhs[..., None])
        assert not bool((sol.info != 0).any())
        beta = sol.result.squeeze(-1)
    else:
        fields = []
        cache = {}
        for (j, index) in enumerate(result['indices']):
            index = int(index)
            if index not in cache:
                cache[index] = weights(xyz, query_xyz, keys[index], kernel, fixed)
            w = cache[index]
            denom = w @ x[:, j].square()
            assert bool((denom > 1e-14).all())
            fields.append(w @ (x[:, j] * result['partial'][:, j]) / denom)
        beta = torch.stack(fields, dim=1)
    prediction = (query_x * beta).sum(1)
    assert bool(torch.isfinite(prediction).all()) and bool(torch.isfinite(beta).all())
    return (prediction, beta)
