"""Registered finite-checkpoint continuation of the frozen 64-direction series.

Ordinary finite fits follow the exact-parity loop. Inner divergence restores its
lowest-inner-RMSE saved checkpoint. A final refit divergence restores the latest
finite scheduled checkpoint, selected solely by numerical validity, and reports
its actual epoch and failure. Every one of the three seeds remains represented.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import gc, json, os, sys, time
import numpy as np, torch
import run_matched_series as w

def train(data, name, recipe, epochs, source, mm_source, seed, tuning):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    (model, opt, predict) = w.make_model(data, name, recipe, source, mm_source)
    n = data['n']
    logs = []
    best = float('inf')
    best_epoch = 0
    checked = False
    steps = 0
    generator = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    stopped = None

    def state():
        return {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}

    def evaluate():
        model.eval()
        pred = []
        coef = []
        with torch.no_grad():
            for begin in range(n, len(data['full_x']), 256):
                (yp, beta) = predict(slice(begin, begin + 256))
                pred.append(yp.cpu().numpy())
                coef.append(beta.cpu().numpy())
        return (np.concatenate(pred), np.concatenate(coef))
    (initial, _) = evaluate()
    assert np.isfinite(initial).all(), 'Initial prediction invalid; stop for review.'
    safe = state()
    safe_epoch = 0
    best_state = safe
    if tuning:
        best = float(np.sqrt(np.mean((initial - data['y_valid']) ** 2)))
        assert np.isfinite(best)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device='cuda', dtype=torch.float64)
        if name in w.MM_MODELS:
            batches = ['fit']
        else:
            batches = [torch.tensor(a, device='cuda') for a in np.array_split(torch.randperm(n, generator=generator).numpy(), max(1, int(np.ceil(n / 128))))]
        for (batch_index, ids) in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            (yp, _) = predict(ids)
            y = data['y_fit'] if isinstance(ids, str) else data['y_fit'][ids]
            loss = ((yp - y) / 10).square().mean()
            assert loss.is_cuda
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert all((p.is_cuda for p in model.parameters())) and grads and all((g.is_cuda for g in grads))
            checked = True
            finite = torch.cat([loss.detach().reshape(1), *[g.detach().reshape(-1) for g in grads]]).isfinite().all()
            if not bool(finite):
                stopped = dict(reason='nonfinite_loss_or_gradient', attempted_epoch=epoch, batch_index=batch_index, optimizer_step_refused=True)
                break
            opt.step()
            steps += 1
            loss_sum.add_(loss.detach().double() * (n if isinstance(ids, str) else len(ids)))
        if stopped:
            break
        if epoch % 8 == 0 or epoch == epochs:
            (yp, _) = evaluate()
            snapshot = state()
            if not np.isfinite(yp).all() or not all((torch.isfinite(v).all() for v in snapshot.values())):
                stopped = dict(reason='nonfinite_scheduled_checkpoint', attempted_epoch=epoch)
                break
            safe = snapshot
            safe_epoch = epoch
            if tuning:
                rmse = float(np.sqrt(np.mean((yp - data['y_valid']) ** 2)))
                assert np.isfinite(rmse)
                logs.append(dict(epoch=epoch, train_mse_scaled=float(loss_sum) / n, inner_rmse_pp=rmse))
                if rmse < best - 0.0001:
                    best = rmse
                    best_epoch = epoch
                    best_state = snapshot
                if epoch >= 64 and epoch - best_epoch >= 64:
                    break
    if tuning:
        model.load_state_dict(best_state)
        actual = best_epoch
    elif stopped:
        model.load_state_dict(safe)
        actual = safe_epoch
    else:
        actual = epochs
    (yp, beta) = evaluate()
    assert np.isfinite(yp).all() and np.isfinite(beta).all()
    torch.cuda.synchronize()
    result = dict(seed=seed, epochs_run=epoch if epochs else 0, best_epoch=actual, actual_checkpoint_epoch=actual, nominal_epoch_budget=epochs, best_inner_rmse=best if tuning else None, seconds=time.perf_counter() - start, logs=logs, peak_allocated_bytes=torch.cuda.max_memory_allocated(), all_training_devices_cuda=checked, completed_optimizer_steps=steps, cap_active=bool(tuning and (not stopped) and (epoch == epochs) and (best_epoch > epochs - 64)) if epochs else False, recipe=recipe, numerical_stop=stopped, checkpoint_policy='v5: inner minimum validation loss; refit latest finite scheduled epoch upon divergence.', outer_targets_opened=False, performance_backend='Combined per-batch CUDA finite reduction; exact parity when no numerical stop')
    cpu = state()
    del model, opt, predict, best_state, safe
    gc.collect()
    torch.cuda.empty_cache()
    return (result, yp, beta, cpu)

def replay_existing(data, name, choice, file, source, mm):
    saved = torch.load(file, map_location='cpu', weights_only=True)
    assert saved['outer_input_sha256'] == data['input_sha256'] and saved['case'] == data['case'] and (saved['model'] == name)
    assert saved['recipe'] == choice['recipe'] and saved['epochs'] == choice['epochs']
    (model, opt, predict) = w.make_model(data, name, choice['recipe'], source, mm)
    model.load_state_dict(saved['state_dict'])
    model.eval()
    pred = []
    coef = []
    with torch.no_grad():
        for begin in range(data['n'], len(data['full_x']), 256):
            (yp, beta) = predict(slice(begin, begin + 256))
            pred.append(yp.cpu().numpy())
            coef.append(beta.cpu().numpy())
    (yp, beta) = (np.concatenate(pred), np.concatenate(coef))
    assert np.isfinite(yp).all() and np.isfinite(beta).all()
    result = dict(seed=int(file.stem.split('_')[-1]), epochs_run=saved.get('actual_epochs', saved['epochs']), actual_checkpoint_epoch=saved.get('actual_epochs', saved['epochs']), best_epoch=saved.get('actual_epochs', saved['epochs']), nominal_epoch_budget=saved['epochs'], seconds=None, peak_allocated_bytes=None, all_training_devices_cuda=None, recovered_existing_checkpoint=True, new_training_executed=False, checkpoint_sha256=w.sha(file), recovery='Original writer emitted this checkpoint only after successful CUDA fit; numerical validity and GPU inference independently replayed. Historical hot-loop timer was not saved before worker failure.')
    del model, opt, predict, saved
    gc.collect()
    torch.cuda.empty_cache()
    return (result, yp, beta)

def run_case(spec, cfg, source, mm):
    case = spec['case']
    inner = None
    outer = None
    for name in cfg['classical'] + cfg['author_models'] + cfg['mm_models']:
        folder = w.R / 'runs' / case / name
        folder.mkdir(parents=True, exist_ok=True)
        done = folder / 'COMPLETE.json'
        if done.exists():
            rec = json.loads(done.read_bytes())
            assert w.sha(folder / 'PREDICTIONS.npz') == rec['prediction_sha256']
            continue
        if inner is None:
            inner = w.load(spec, 'inner')
        if outer is None:
            outer = w.load(spec, 'outer')
            outer['case'] = case
            outer['input_sha256'] = spec['outer_sha256']
        if name in cfg['classical']:
            started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            (_, choice) = w.classical(inner, name)
            w.write(folder / 'SEALED_SELECTION.json', dict(inner_only=True, selection=choice))
            (yp, _) = w.classical(outer, name, choice)
            np.savez_compressed(folder / 'PREDICTIONS.npz', predictions=np.repeat(yp[None, :], 3, axis=0))
            rec = dict(model=name, case=case, deterministic=True, fitting_stages=2, new_neural_fits=0, seconds=time.perf_counter() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(), outer_target_opened=False)
        else:
            recipes = cfg['author_recipes'] if name in w.AUTHOR_MODELS else cfg['mm_recipes']
            curves = folder / 'INNER_LEARNING_CURVES.json'
            old = json.loads(curves.read_bytes()) if curves.exists() else []
            records = []
            for (j, recipe) in enumerate(recipes):
                if j < len(old):
                    candidate = old[j]
                    assert candidate['recipe'] == recipe and candidate['seed'] == w.SEEDS[0] and np.isfinite(candidate['best_inner_rmse'])
                    assert candidate['epochs_run'] <= cfg['max_epochs']
                    records.append(candidate)
                else:
                    (result, *_) = train(inner, name, recipe, cfg['max_epochs'], source, mm, w.SEEDS[0], True)
                    records.append(result)
                w.write(curves, records)
            index = int(np.argmin([v['best_inner_rmse'] for v in records]))
            choice = dict(recipe_index=index, recipe=recipes[index], epochs=records[index]['best_epoch'], inner_only=True, inner_input_sha256=spec['inner_sha256'])
            prior_selection = folder / 'SEALED_SELECTION.json'
            if prior_selection.exists():
                assert json.loads(prior_selection.read_bytes()) == choice, 'Inner selection changed during recovery.'
            w.write(prior_selection, choice)
            pred = []
            coef = []
            refits = []
            for seed in w.SEEDS:
                cp = folder / f'CHECKPOINT_{seed}.pt'
                if cp.exists():
                    (result, yp, beta) = replay_existing(outer, name, choice, cp, source, mm)
                else:
                    (result, yp, beta, state) = train(outer, name, choice['recipe'], choice['epochs'], source, mm, seed, False)
                    torch.save(dict(state_dict=state, recipe=choice['recipe'], epochs=choice['epochs'], actual_epochs=result['actual_checkpoint_epoch'], model=name, case=case, outer_input_sha256=spec['outer_sha256'], extra_mean=torch.tensor(outer['extra_mean']), extra_sd=torch.tensor(outer['extra_sd']), finite_checkpoint_policy='v5', numerical_stop=result['numerical_stop']), cp)
                    result['checkpoint_sha256'] = w.sha(cp)
                pred.append(yp)
                coef.append(beta)
                refits.append(result)
            np.savez_compressed(folder / 'PREDICTIONS.npz', predictions=np.stack(pred), coefficients=np.stack(coef))
            rec = dict(model=name, case=case, tuning=records, selected=choice, refits=refits, outer_target_opened=False, planned_seeds=w.SEEDS, numerical_checkpoint_policy_sha256=w.sha(w.R / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json'))
        rec['prediction_sha256'] = w.sha(folder / 'PREDICTIONS.npz')
        w.write(done, rec)
        w.write(w.R / 'RUN_STATE.json', dict(pid=os.getpid(), last_case=case, last_model=name, status='running', updated_epoch=time.time()))
        print(json.dumps(dict(case=case, model=name, status='predictions_and_receipt_complete', outer_target_opened=False)), flush=True)
    del inner, outer
    gc.collect()
    torch.cuda.empty_cache()

def main():
    cfg = w.freeze()
    revision = json.loads((w.R / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json').read_bytes())
    assert revision['entry_sha256'] == w.sha(__file__)
    assert revision['preserves_successful_fits'] and revision['no_held_target_selection']
    lock = w.R / 'RUN.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        runtime = w.author.admission()
        source = w.author.authors()
        mm = w.old.original_worker()
        w.write(w.R / 'CUDA_RUNTIME.json', runtime)
        for spec in cfg['case_specs']:
            run_case(spec, cfg, source, mm)
        w.write(w.R / 'RUN_STATE.json', dict(pid=os.getpid(), status='complete', cases=64, outer_target_opened=False))
    except Exception as error:
        w.write(w.R / 'RUN_STATE.json', dict(pid=os.getpid(), status='failed', error=str(error), outer_target_opened=False))
        raise
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
