"""Reload every selected neural checkpoint without opening outer targets."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse, json, gc, time
from pathlib import Path
import numpy as np, torch
import run_matched_series as w

def verify_case(spec, source, mm):
    case = spec['case']
    data = w.load(spec, 'outer')
    rows = []
    for name in [*w.AUTHOR_MODELS, *w.MM_MODELS]:
        folder = w.R / 'runs' / case / name
        receipt = json.loads((folder / 'COMPLETE.json').read_bytes())
        assert not receipt['outer_target_opened']
        assert w.sha(folder / 'PREDICTIONS.npz') == receipt['prediction_sha256']
        with np.load(folder / 'PREDICTIONS.npz', allow_pickle=False) as arrays:
            pred = arrays['predictions']
            coeff = arrays['coefficients']
        x = data['full_x'] if name in w.AUTHOR_MODELS else data['native_x'] if mm.VARIANTS.get(name, 'x') == 'x' else data[mm.VARIANTS[name]]
        xp = x[data['n']:]
        with torch.no_grad():
            actual_dot = (torch.as_tensor(coeff, device='cuda') * xp[None, :, :]).sum(2).cpu().numpy()
        algebra = float(abs(actual_dot - pred).max())
        assert algebra < 0.0001, (name, algebra)
        xp_cpu = xp.cpu().numpy()
        cpu32 = float(abs((coeff * xp_cpu[None, :, :]).sum(2) - pred).max())
        products = coeff.astype('float64') * xp_cpu.astype('float64')[None, :, :]
        delta64 = abs(products.sum(2) - pred)
        cpu64 = float(delta64.max())
        unit_roundoff = np.finfo(np.float32).eps / 2
        operations = 2 * xp.shape[1] + 1
        gamma = operations * unit_roundoff / (1 - operations * unit_roundoff)
        bound = gamma * abs(products).sum(2) + unit_roundoff * abs(pred)
        assert np.all(delta64 <= bound + 1e-07), (name, 'Beyond_float32_roundoff_bound')
        for (i, seed) in enumerate(w.SEEDS):
            checkpoint = folder / f'CHECKPOINT_{seed}.pt'
            assert w.sha(checkpoint) == receipt['refits'][i]['checkpoint_sha256']
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            load_start = time.perf_counter()
            (model, opt, predict) = w.make_model(data, name, receipt['selected']['recipe'], source, mm)
            model.load_state_dict(saved['state_dict'])
            model.eval()
            recovered = []
            torch.cuda.synchronize()
            model_reference_setup_seconds = time.perf_counter() - load_start
            parameters = sum((p.numel() for p in model.parameters()))
            with torch.no_grad():
                predict(slice(data['n'], min(data['n'] + 128, len(data['full_x']))))
            torch.cuda.synchronize()
            timing_start = time.perf_counter()
            with torch.no_grad():
                for begin in range(data['n'], len(data['full_x']), 256):
                    (yp, _) = predict(slice(begin, begin + 256))
                    recovered.append(yp.cpu().numpy())
            torch.cuda.synchronize()
            warm_sweep_seconds = time.perf_counter() - timing_start
            native_seconds = warm_sweep_seconds
            if name in w.MM_MODELS:
                torch.cuda.synchronize()
                native_start = time.perf_counter()
                with torch.no_grad():
                    native = predict(slice(data['n'], len(data['full_x'])))[0].cpu().numpy()
                torch.cuda.synchronize()
                native_seconds = time.perf_counter() - native_start
                assert abs(native - pred[i]).max() < 1e-05
            error = float(abs(np.concatenate(recovered) - pred[i]).max())
            assert error < 1e-05, (name, seed, error)
            rows.append(dict(case=case, model=name, seed=seed, checkpoint_sha256=w.sha(checkpoint), maximum_replay_error_pp=error, maximum_coefficient_dot_error_pp=algebra, outer_target_opened=False, CPU_numpy_float32_reduction_difference_pp=cpu32, independent_float64_dot_difference_pp=cpu64, independent_float64_dot_within_float32_roundoff_bound=True, algebra_reference='Original float32 CUDA multiplication and reduction; thresholds unchanged. NumPy reduction differences separately retained.', parameters=parameters, reference_and_model_setup_seconds=model_reference_setup_seconds, warm_held_sweep_seconds=warm_sweep_seconds, held_records=len(pred[i]), warm_held_records_per_second=len(pred[i]) / warm_sweep_seconds, native_field_inference_seconds=native_seconds, native_field_records_per_second=len(pred[i]) / native_seconds, inference_boundary='Common 256-row requests and optimized native field strategy are separate. MM native uses one complete field pass, independently checked against saved predictions; authors retain 256-row batching. Setup excluded, result transfers included.'))
            del model, opt, predict, saved
            gc.collect()
            torch.cuda.empty_cache()
    w.write(w.R / f'CHECKPOINT_REPLAY_{case}.json', dict(verified=len(rows), rows=rows, outer_target_opened=False))
    del data
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(dict(case=case, verified_checkpoints=len(rows), maximum_replay_error_pp=max((x['maximum_replay_error_pp'] for x in rows)), outer_target_opened=False)), flush=True)
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', default='C01')
    p.add_argument('--all', action='store_true')
    a = p.parse_args()
    config = w.freeze()
    specs = config['case_specs'] if a.all else [next((x for x in config['case_specs'] if x['case'] == a.case))]
    w.author.admission()
    source = w.author.authors()
    mm = w.old.original_worker()
    rows = []
    for spec in specs:
        rows.extend(verify_case(spec, source, mm))
    if a.all:
        w.write(w.R / 'ALL_CHECKPOINTS_REPLAYED.json', dict(cases=len(specs), verified=len(rows), maximum_replay_error_pp=max((v['maximum_replay_error_pp'] for v in rows)), outer_target_opened=False))
if __name__ == '__main__':
    main()
