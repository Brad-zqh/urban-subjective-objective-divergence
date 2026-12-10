"""Separate matched benchmark for the recovered six-core input version.

Reuses the admitted v5 optimizer loop and author networks, not old fitted
states. Raw AV enters a declared51-input fusion branch, separate from S.
The current old-input benchmark and original VAL/TEST remain unchanged.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import argparse, contextlib, gc, io, json, os, shutil, sys, time
import numpy as np, torch
import run_matched_series as w
import run_stable_registered_series as stable
BASE = Path(__file__).resolve().parent
MEAS = BASE.parent / 'measurement_full_coverage_20261121/six_core_candidate'
OUT = BASE.parent / 'gnnwr_recovered_core_benchmark_20261121'
OUT.mkdir(exist_ok=True)
ORIGINAL_MAKE_MODEL = w.make_model

def configure():
    w.R = OUT
    w.load = load
    w.make_model = make_model

def freeze():
    policy = OUT / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json'
    if policy.exists():
        assert w.sha(policy) == w.sha(BASE / policy.name)
    else:
        shutil.copyfile(BASE / policy.name, policy)
    audit = json.loads((MEAS / 'INDEPENDENT_INPUT_AUDIT.json').read_bytes())
    assert audit['status'] == 'passed' and audit['designs'] == 128
    receipt = json.loads((MEAS / 'COMPLETE.json').read_bytes())
    lookup = {s['case']: s for s in receipt['records']}
    assert audit['original_receipt_sha256'] == w.sha(MEAS / 'COMPLETE.json')
    admission = json.loads((MEAS / 'cuda_admission/COMPLETE.json').read_bytes())
    assert admission['status'] == 'passed' and len(admission['models']) == 7
    old = json.loads((BASE / 'FROZEN_MATCHED_SERIES.json').read_bytes())
    specs = []
    for spec in old['case_specs']:
        name = spec['case']
        outer = MEAS / name / 'MODEL_DESIGN.npz'
        inner = MEAS / (name + '_I1') / 'MODEL_DESIGN.npz'
        assert w.sha(outer) == lookup[name]['model_design_sha256'] and w.sha(inner) == lookup[name + '_I1']['model_design_sha256']
        specs.append(dict(case=name, outer=str(outer), outer_sha256=w.sha(outer), inner=str(inner), inner_sha256=w.sha(inner), outer_fitting_targets=str(w.PARENT / 'nested_refinement/FIT_INPUT_LOCAL_ONLY' / f'{name}_fit.npz'), inner_fitting_targets=str(w.PARENT / 'nested_refinement/FIT_INPUT_LOCAL_ONLY' / f'{name}_I1_fit.npz'), outer_fitting_targets_pack_sha256=w.sha(w.PARENT / 'nested_refinement/FIT_INPUT_LOCAL_ONLY' / f'{name}_fit.npz'), inner_fitting_targets_pack_sha256=w.sha(w.PARENT / 'nested_refinement/FIT_INPUT_LOCAL_ONLY' / f'{name}_I1_fit.npz')))
    config = {k: old[k] for k in ['classical', 'author_models', 'mm_models', 'seeds', 'max_epochs', 'min_epochs', 'patience_epochs', 'evaluation_interval', 'batch_size', 'author_recipes', 'mm_recipes', 'mm_anchor', 'ridge_candidates', 'gwr_gtwr_candidates', 'inner_selection', 'dropout', 'warm_start', 'stopping', 'target']}
    config.update(date='2026-11-21', case_count=64, case_specs=specs, measurement_version='source-recovered six-core within-year TRAIN ranks + raw AV auxiliary branch', dimensions=['D1', 'D2', 'D3', 'D4', 'D6', 'D8'], input_audit_sha256=w.sha(MEAS / 'INDEPENDENT_INPUT_AUDIT.json'), measurement_protocol_sha256=w.sha(MEAS / 'FROZEN_PROTOCOL.json'), parent_benchmark_config_sha256=w.sha(BASE / 'FROZEN_MATCHED_SERIES.json'), author_source_sha256=w.sha(w.author.AUTHOR / 'src/model.py'), mm_source_sha256=w.sha(w.PARENT / 'nonlinear_refinement/worker.py'), stable_training_loop_sha256=w.sha(stable.__file__), shared_worker_sha256=w.sha(w.__file__), entry_sha256=w.sha(__file__), information='All methods share the new numeric controls/M/D/pair flags, five source contexts and51 raw AV/availability columns. MM uses declared native branches and original provisional relation graphs.', video='25 raw scene/motion/audio/title fields with25 fit-variable availability flags and one coverage flag; values never added to S.', new_mm_architecture='Original Regression; fusion input Linear changed from channels*9+11 to channels*9+51. All other modules unchanged, parameters newly initialized.', preprocessing='Existing numeric controls preserved; source-recovered six-core M/D standardization and flags fit-only. Expanded author/classical context/AV scaling fit-only. Inactive fit columns remain zero.', comparison='Same15methods,64directions,3recipes,384epochcap,3seeds as old common-budget benchmark. New input version, all models must refit; no old checkpoint adoption.', retained_native_tract_years=8440, paired_native_tract_years=7757, original_VAL_TEST_unchanged=True, proxy_analysis=True, formal=False, score_release='All960model-directions and2112independent checkpoint replays required.', manuscript_automatically_replaced=False)
    file = OUT / 'FROZEN_MATCHED_SERIES.json'
    if file.exists():
        previous = json.loads(file.read_bytes())
        if previous != config:
            assert {k: v for (k, v) in previous.items() if k != 'entry_sha256'} == {k: v for (k, v) in config.items() if k != 'entry_sha256'}
            assert not list((OUT / 'runs').glob('*/*/COMPLETE.json'))
            prior_admission = OUT / 'CUDA_ADMISSION.json'
            if prior_admission.exists():
                with (OUT / 'ENGINEERING_ADMISSION_HISTORY.jsonl').open('a', encoding='utf8') as log:
                    log.write(json.dumps(dict(receipt_sha256=w.sha(prior_admission), receipt=json.loads(prior_admission.read_bytes()), superseded_before_registered_fitting=True)) + '\n')
            amendment = dict(previous_config_sha256=w.sha(file), previous_entry_sha256=previous['entry_sha256'], new_entry_sha256=config['entry_sha256'], reason='Pre-execution software admission: author float32/MM moment float64; policy receipt available before first completion; reuse the existing CUDA runtime during sequential replay. Revalidate after entry hash change.', scientific_inputs_models_and_budget_unchanged=True, held_targets_opened=False)
            with (OUT / 'PRE_EXECUTION_SOFTWARE_AMENDMENTS.jsonl').open('a', encoding='utf8') as log:
                log.write(json.dumps(amendment) + '\n')
            w.write(file, config)
    else:
        w.write(file, config)
    return config

def load(spec, which):
    path = Path(spec[which])
    assert w.sha(path) == spec[which + '_sha256']
    with np.load(path, allow_pickle=False) as a:
        n = int(a['n'])
        sizes = a['relation_sizes'].tolist()
        values = {k: a[k].copy() for k in ['x', 'x_coverage', 'x_no_video', 'x_no_fill', 'x_no_d', 'xyz', 'context', 'covered', 'pairs', 'video_auxiliary']}
    target = Path(spec[which + '_fitting_targets'])
    assert w.sha(target) == spec[which + '_fitting_targets_pack_sha256']
    with np.load(target, allow_pickle=False) as a:
        assert int(a['n']) == n and np.array_equal(a['xyz'], values['xyz'])
        values['y_fit'] = a['y_fit'].copy()
        y_valid = a['y_tune'].copy() if which == 'inner' else None
    extra = np.c_[values['context'].reshape(len(values['x']), -1), values['video_auxiliary']]
    mu = extra[:n].mean(0)
    sd = extra[:n].std(0)
    extra = (extra - mu) / np.where(sd > 1e-08, sd, 1)
    extra[:, sd <= 1e-08] = 0
    full = np.c_[values['x'], extra].astype(np.float32)
    beta = np.linalg.lstsq(full[:n].astype(float), values['y_fit'].astype(float) / 10, rcond=1e-08)[0]
    data = {k: torch.as_tensor(v, device='cuda', dtype=torch.float32) for (k, v) in values.items()}
    data.update(n=n, relation_sizes=sizes, y_valid=y_valid, full_x=torch.as_tensor(full, device='cuda'), native_x=data['x'], beta=torch.as_tensor(beta, device='cuda', dtype=torch.float32), field_raw=values, extra_mean=mu, extra_sd=sd)
    return data

def make_model(data, name, recipe, source, mm):
    if name in w.AUTHOR_MODELS:
        return ORIGINAL_MAKE_MODEL(data, name, recipe, source, mm)
    field = mm.VARIANTS.get(name, 'x')
    x = data['native_x'] if field == 'x' else data[field]
    block = {k: v for (k, v) in data.items() if isinstance(v, torch.Tensor)}
    block['x'] = x
    block['xyz'] = block['xyz'].double()
    (st, dist, anchor) = w.old.prepare((block, data['n'], data['relation_sizes']), 'x', (0.5, 0.5), 1.0, mm)
    av = data['video_auxiliary'].clone()
    if name in ['MM_no_video', 'MM_video_coverage_only']:
        av.zero_()
        if name == 'MM_video_coverage_only':
            av[:, -1] = data['video_auxiliary'][:, -1]
    model = mm.Regression(data['n'], x.shape[1], data['context'].shape[1], name)
    model.fusion[0] = torch.nn.Linear(data['context'].shape[1] * 9 + av.shape[1], 32)
    model = model.cuda()
    model.magnitude = recipe['magnitude']
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=0.01)
    args = (x, dist, st, data['context'], av, data['pairs'], data['relation_sizes'], data['n'], anchor)

    def predict(ids):
        if isinstance(ids, str) and ids == 'fit':
            return model.output(*args, fit=True)
        (yp, beta) = model.output(*args, fit=False)
        return (yp[ids], beta[ids])
    return (model, optimizer, predict)

def admission(config):
    w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.04)
    source = w.author.authors()
    mm = w.old.original_worker()
    data = load(config['case_specs'][0], 'inner')
    records = []
    for name in w.AUTHOR_MODELS + w.MM_MODELS:
        recipe = config['author_recipes'][0] if name in w.AUTHOR_MODELS else config['mm_recipes'][1]
        (result, pred, beta, state) = stable.train(data, name, recipe, 8, source, mm, w.SEEDS[0], False)
        assert result['all_training_devices_cuda'] and np.isfinite(pred).all() and (result['actual_checkpoint_epoch'] == 8)
        (model, optimizer, predict) = make_model(data, name, recipe, source, mm)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            replayed = np.concatenate([predict(slice(j, j + 256))[0].cpu().numpy() for j in range(data['n'], len(data['full_x']), 256)])
        error = float(abs(pred - replayed).max())
        assert error < 1e-05
        x = data['full_x'] if name in w.AUTHOR_MODELS else data[mm.VARIANTS.get(name, 'x')]
        algebra = float(abs((beta * x[data['n']:].cpu().numpy()).sum(1) - pred).max())
        assert algebra < 0.0001
        records.append(dict(model=name, epochs=8, cuda_backward_verified=True, peak_allocated_bytes=result['peak_allocated_bytes'], checkpoint_replay_error=error, coefficient_dot_error=algebra, outer_targets_opened=False, scientific_benchmark_complete=False))
        del model, optimizer, predict, state
        gc.collect()
        torch.cuda.empty_cache()
    w.write(OUT / 'CUDA_ADMISSION.json', dict(status='passed', records=records, config_sha256=w.sha(OUT / 'FROZEN_MATCHED_SERIES.json'), entry_sha256=w.sha(__file__), inner_fit_and_valid_scope='Only first fixed TRAIN-inner fitting targets used for8epoch shape/stability checks; no held-target selection.', outer_targets_opened=False, neural_scientific_runs_completed=0))
    print(json.dumps(dict(status='passed', models=len(records), maximum_replay_error=max((r['checkpoint_replay_error'] for r in records)))))

def run(config):
    audit = json.loads((OUT / 'CUDA_ADMISSION.json').read_bytes())
    assert audit['status'] == 'passed' and audit['config_sha256'] == w.sha(OUT / 'FROZEN_MATCHED_SERIES.json')
    assert audit['entry_sha256'] == w.sha(__file__)
    lock = OUT / 'RUN.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        runtime = w.author.admission()
        source = w.author.authors()
        mm = w.old.original_worker()
        w.write(OUT / 'CUDA_RUNTIME.json', runtime)
        w.write(OUT / 'CURRENT_HOSTED_RUN.json', dict(pid=os.getpid(), entry=str(Path(__file__)), entry_sha256=w.sha(__file__), input_version=config['measurement_version']))
        for spec in config['case_specs']:
            stable.run_case(spec, config, source, mm)
        w.write(OUT / 'RUN_STATE.json', dict(pid=os.getpid(), status='complete', cases=64, outer_targets_opened=False))
    except Exception as error:
        w.write(OUT / 'RUN_STATE.json', dict(pid=os.getpid(), status='failed', error=str(error), outer_targets_opened=False))
        raise
    finally:
        lock.unlink(missing_ok=True)

def replay(config):
    import verify_checkpoint_replay as check
    assert torch.cuda.is_available() and torch.get_num_threads() == 1
    source = w.author.authors()
    mm = w.old.original_worker()
    rows = []
    for spec in config['case_specs']:
        rows.extend(check.verify_case(spec, source, mm))
    assert len(rows) == 2112
    w.write(OUT / 'ALL_CHECKPOINTS_REPLAYED.json', dict(cases=64, verified=len(rows), maximum_replay_error_pp=max((r['maximum_replay_error_pp'] for r in rows)), outer_target_opened=False))

def score_and_render(config):
    density = OUT / 'density_support'
    density.mkdir(exist_ok=True)
    for source in (BASE / 'density_support').iterdir():
        if source.is_file():
            dest = density / source.name
            if dest.exists():
                assert w.sha(dest) == w.sha(source)
            else:
                shutil.copyfile(source, dest)
    policy = OUT / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json'
    if not policy.exists():
        shutil.copyfile(BASE / policy.name, policy)
    import score_completed_series as scoring
    scoring.R = OUT
    with contextlib.redirect_stdout(io.StringIO()):
        scoring.main()
    file = OUT / 'scored/RESULTS.json'
    report = json.loads(file.read_bytes())
    report.update(measurement_version_changed=True, measurement_version=config['measurement_version'], measurement_input_audit_sha256=config['input_audit_sha256'], new_mm_fusion_input_width=51, old_model_checkpoints_reused=False, wrapper_entry_sha256=w.sha(__file__))
    w.write(file, report)
    import plot_completed_series as plot
    plot.R = OUT
    plot.main()
    print(json.dumps(dict(status='new_input_benchmark_scored_and_rendered', cases=64, models=15, measurement_version=config['measurement_version'], manuscript_updated=False)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['freeze', 'admit', 'run_all'])
    args = parser.parse_args()
    configure()
    config = freeze()
    if args.mode == 'freeze':
        print('New recovered-input benchmark frozen; no training or held scoring.')
        return
    if args.mode == 'admit':
        admission(config)
        return
    run(config)
    replay(config)
    sys.argv = [str(Path(__file__))]
    score_and_render(config)
if __name__ == '__main__':
    main()
