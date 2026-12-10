"""Source-checked kernel references for the100-realization controlled simulation.

Analytic CUDA fits only; no neural training, health outcome or coefficient truth.
All failures/cap-active fits retained; no success-only average or held selection.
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
import argparse, gc, json, os, sys, time
import numpy as np, torch
import author_cuda_pilot as author
import run_matched_series as w
import kernel_reference_operator as op
ROOT = Path(__file__).resolve().parent
R = ROOT / 'known_truth/kernel_references'
R.mkdir(exist_ok=True)

def variants():
    result = [dict(name='GWR_AFG', multiscale=False, kernel='gaussian', fixed=True, criterion='AICc', spatial_only=True), dict(name='GWR_AAB', multiscale=False, kernel='bisquare', fixed=False, criterion='AICc', spatial_only=True)]
    for (multi, prefix) in [(False, 'GTWR'), (True, 'MGTWR')]:
        for (criterion, c) in [('CV', 'C'), ('AICc', 'A')]:
            for (kernel, k) in [('gaussian', 'G'), ('bisquare', 'B')]:
                result.append(dict(name=prefix + '_' + c + 'A' + k, multiscale=multi, kernel=kernel, fixed=False, criterion=criterion, spatial_only=False))
    return result

def grid(n, fixed, spatial_only):
    widths = [8.0, 16.0, 32.0, 64.0] if fixed else [min(n, max(5, int(np.ceil(n * f)))) for f in [0.1, 0.25, 0.5, 0.9]]
    return [(bw, tau) for tau in ([0.0] if spatial_only else [0.0, 0.01, 0.1, 1.0, 10.0]) for bw in widths]

def freeze():
    original = ROOT / 'known_truth/FROZEN_SIMULATION_PROTOCOL.json'
    config = dict(repetitions=list(range(1, 101)), variants=variants(), adaptive_neighbor_fractions=[0.1, 0.25, 0.5, 0.9], fixed_spatial_bandwidths=[8.0, 16.0, 32.0, 64.0], temporal_tau=[0.0, 0.01, 0.1, 1.0, 10.0], max_backfit_iterations=200, soc_tolerance=1e-05, proximity='sqrt(spatial_squared_distance + tau * time_squared_distance), native abstract simulation units; adaptive kth distance times1.0000001.', source_simulation_protocol_sha256=w.sha(original), source_model_sha256=w.sha(author.AUTHOR / 'src/mgtwr/model.py'), source_function_sha256=w.sha(author.AUTHOR / 'src/mgtwr/function.py'), source_diagnostics_sha256=w.sha(author.AUTHOR / 'src/mgtwr/diagnosis.py'), operator_sha256=w.sha(op.__file__), entry_sha256=w.sha(__file__), held_operator='Single-scale local multivariable fit; MGTWR per-coefficient weighted regression of final fit-side partial responses. No inherited initial-bandwidth GTWR.predict.', fitting_reference='Only outer fitting sample. Source CV means leave-one-out hat criterion; AICc uses supplied diagnosis.py expression. Different calibration criterion from shared geographic-inner neural protocol, reported separately.', search_adaptation='Declared finite grid, not source continuous golden-section reproduction. Same x1/x2 and observed geometry as every controlled-simulation model.', failure_policy='Failing variant has a recorded failure and no invented prediction. Score requires all100 registered outcomes and reports unsuccessful variants explicitly.', no_held_target_or_coefficient_truth_opened=True, no_health_outcomes=True, new_neural_fits=0)
    file = R / 'FROZEN_PROTOCOL.json'
    if file.exists():
        previous = json.loads(file.read_bytes())
        if previous != config:
            assert {k: v for (k, v) in previous.items() if k not in ['operator_sha256', 'entry_sha256']} == {k: v for (k, v) in config.items() if k not in ['operator_sha256', 'entry_sha256']}
            assert not list(R.glob('R*/*/COMPLETE.json'))
            with (R / 'PRE_EXECUTION_SOFTWARE_AMENDMENTS.jsonl').open('a', encoding='utf8') as log:
                log.write(json.dumps(dict(previous_protocol_sha256=w.sha(file), previous_operator_sha256=previous['operator_sha256'], new_operator_sha256=config['operator_sha256'], reason='Replace einsum contraction with explicit weighted-moment matrix multiplication to prevent a full-size temporary allocation; rerun native-code numerical parity and real-size CUDA admission.', statistical_equations_search_grid_and_inputs_unchanged=True, scientific_repetitions_completed=0)) + '\n')
            w.write(file, config)
    else:
        w.write(file, config)
    return config

def admit():
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.02)
    sys.path.insert(0, str(author.AUTHOR / 'src'))
    from mgtwr.model import GTWR
    from mgtwr.function import multi_bws
    from mgtwr.diagnosis import get_CV, get_AICc
    rng = np.random.default_rng(20261121)
    n = 40
    xyz = rng.uniform(0, 12, (n, 3))
    x = np.c_[np.ones(n), rng.uniform(0, 1, (n, 2))]
    y = 0.7 + x[:, 1] * 1.2 - x[:, 2] * 0.4 + 0.1 * np.sin(xyz[:, 0])
    query = rng.uniform(0, 12, (9, 3))
    qx = np.c_[np.ones(9), rng.uniform(0, 1, (9, 2))]
    (xx, yy, coords) = [torch.as_tensor(a, dtype=torch.float64, device='cuda') for a in [x, y, xyz]]
    key = (30.0, 0.02)
    stack = op.weights(coords, coords, key, 'gaussian', True)[None, :, :]
    model = GTWR(xyz[:, :2], xyz[:, 2:3], x[:, 1:], y[:, None], *key, kernel='gaussian', fixed=True, constant=True, thread=1)
    source = model.cal_multi()
    source_score = model.cal_aic()
    checks = []
    for (criterion, reference) in [('CV', get_CV(source_score)), ('AICc', get_AICc(source_score))]:
        result = op.fit(xx, yy, stack, [key], criterion, False)
        error = float(abs(result['beta'].cpu().numpy() - source.betas).max())
        score = float(result['initial_candidate_scores'][0])
        assert error < 1e-08 and abs(score - float(reference)) < 1e-08
        (pred, beta) = op.predict(xx, yy, coords, torch.as_tensor(qx, device='cuda'), torch.as_tensor(query, device='cuda'), result, [key], 'gaussian', True, False)
        (native_pred, native_beta) = model.predict(query[:, :2], qx[:, 1:], query[:, 2:3])
        assert abs(pred.cpu().numpy() - native_pred.ravel()).max() < 1e-08
        checks.append(dict(criterion=criterion, joint_coefficient_error=error, criterion_error=abs(score - float(reference)), held_prediction_error=float(abs(pred.cpu().numpy() - native_pred.ravel()).max())))

    def gtwr_func(X, Y, bw, tau):
        return GTWR(xyz[:, :2], xyz[:, 2:3], X, Y, bw, tau, kernel='gaussian', fixed=True, constant=False, thread=1).cal_multi()
    native = multi_bws(key[0], key[1], x, y[:, None], n, 3, 1e-05, False, gtwr_func, lambda X, Y: None, lambda *args: key, [30] * 3, [30] * 3, [0.02] * 3, [0.02] * 3, False)
    result = op.fit(xx, yy, stack, [key], 'CV', True)
    error = float(abs(result['beta'].cpu().numpy() - native[5]).max())
    assert error < 1e-07
    (yy_hat, beta_query) = op.predict(xx, yy, coords, xx, coords, result, [key], 'gaussian', True, True)
    consistency = float(abs((xx * result['beta']).sum(1) - yy_hat).max())
    checks.append(dict(multiscale_fixed_grid_coefficient_error=error, source_iterations=len(native[4]), our_iterations=len(result['logs']), final_fit_point_extension_difference=consistency, converged=result['converged']))
    config = freeze()
    w.write(R / 'OPERATOR_ADMISSION.json', dict(status='passed', checks=checks, analytic_cuda=True, coefficient_truth_opened=False, held_targets_opened=False, software_fixture_only=True, scientific_simulation_completed=False, protocol_sha256=w.sha(R / 'FROZEN_PROTOCOL.json')))
    print(json.dumps(dict(status='passed', checks=checks)))

def run():
    config = freeze()
    admission = json.loads((R / 'OPERATOR_ADMISSION.json').read_bytes())
    assert admission['status'] == 'passed' and admission['protocol_sha256'] == w.sha(R / 'FROZEN_PROTOCOL.json')
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.08)
    lock = R / 'RUN.lock'
    with lock.open('x') as handle:
        handle.write(str(os.getpid()))
    try:
        for rep in config['repetitions']:
            folder = ROOT / 'known_truth' / f'R{rep:03d}'
            with np.load(folder / 'OBSERVABLES.npz', allow_pickle=False) as a:
                fit = a['outer_fit']
                held = a['outer_held']
                allx = a['x']
                allxyz = a['xyz']
            with np.load(folder / 'FIT_TARGETS.npz', allow_pickle=False) as a:
                y = a['outer_y']
            (x, yy, xyz, qx, qxyz) = [torch.as_tensor(v, dtype=torch.float64, device='cuda') for v in [allx[fit], y, allxyz[fit], allx[held], allxyz[held]]]
            for variant in config['variants']:
                out = R / f'R{rep:03d}' / variant['name']
                out.mkdir(parents=True, exist_ok=True)
                done = out / 'COMPLETE.json'
                if done.exists():
                    receipt = json.loads(done.read_bytes())
                    if receipt['status'] == 'success':
                        assert w.sha(out / 'PREDICTIONS.npz') == receipt['prediction_sha256']
                    continue
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                keys = grid(len(fit), variant['fixed'], variant['spatial_only'])
                stack = result = pred = beta = None
                try:
                    stack = torch.stack([op.weights(xyz, xyz, key, variant['kernel'], variant['fixed']) for key in keys])
                    result = op.fit(x, yy, stack, keys, variant['criterion'], variant['multiscale'])
                    (pred, beta) = op.predict(x, yy, xyz, qx, qxyz, result, keys, variant['kernel'], variant['fixed'], variant['multiscale'])
                    torch.cuda.synchronize()
                    np.savez_compressed(out / 'PREDICTIONS.npz', ids=held, predictions=pred.cpu().numpy(), coefficients=beta.cpu().numpy())
                    receipt = dict(status='success', prediction_sha256=w.sha(out / 'PREDICTIONS.npz'), selected_keys=[list(keys[i]) for i in result['indices']], initial_key=list(keys[result['initial']]), initial_candidate_scores=[float(v) if np.isfinite(v) else None for v in result['initial_candidate_scores']], logs=result['logs'], converged=result['converged'], cap_active=bool(variant['multiscale'] and (not result['converged'])))
                except (AssertionError, torch.linalg.LinAlgError) as error:
                    receipt = dict(status='failed', error_type=type(error).__name__, reason=str(error), prediction_invented=False)
                finally:
                    del stack, result, pred, beta
                receipt.update(repetition=rep, model=variant['name'], variant=variant, seconds=time.perf_counter() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(), fitting_rows=len(fit), held_rows=len(held), held_targets_opened=False, coefficient_truth_opened=False, new_neural_fits=0)
                w.write(done, receipt)
                w.write(R / 'RUN_STATE.json', dict(pid=os.getpid(), status='running', repetition=rep, last_model=variant['name']))
                print(json.dumps({k: receipt[k] for k in ['repetition', 'model', 'status']}), flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            del x, yy, xyz, qx, qxyz
            gc.collect()
            torch.cuda.empty_cache()
        w.write(R / 'RUN_STATE.json', dict(pid=os.getpid(), status='complete', repetitions=100, variants=10, held_targets_opened=False, coefficient_truth_opened=False))
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['admit', 'run'])
    args = parser.parse_args()
    admit() if args.mode == 'admit' else run()
