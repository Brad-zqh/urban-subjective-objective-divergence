"""All21 frozen physical-environment targets on the video8 model; CUDA only."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, time, json, gc
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np, pandas as pd, torch
import run_video8 as v

def main():
    out = v.OUT / 'postprocess/planning7'
    out.mkdir(parents=True, exist_ok=True)
    p1 = v.BASE / 'postprocess/planning'
    p2 = v.G / 'planning_extension_20261206/zero_intensity_correction/primary'
    sources = []
    order = []
    for root in [p1, p2]:
        prepared = json.loads((root / 'INPUTS_COMPLETE.json').read_bytes())
        lookup = {r['case']: r for r in prepared['cases']}
        assert len(lookup) == 64
        order.extend(prepared['scenario_order'])
        sources.append((root, lookup))
    assert len(order) == 21
    protocol = dict(model='MM_VIDEO8', actions=order, scenario_count=21, model_protocol_sha256=v.sha(v.OUT / 'FROZEN_MATCHED_VIDEO8.json'), input_manifests={str(root / 'INPUTS_COMPLETE.json'): v.sha(root / 'INPUTS_COMPLETE.json') for (root, _) in sources}, code_sha256=v.sha(__file__), case_count=64, seeds=[20261121, 20261122, 20261123], perceptions_and_context_fixed=True, numeric_O_changes_M_and_D=True, zero_intensity_C20_corrected=True, new_training=0, held_health_targets_opened=False)
    pf = out / 'FROZEN_PROTOCOL.json'
    if pf.exists():
        assert json.loads(pf.read_bytes()) == protocol
    else:
        v.save(pf, protocol)
    v.w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.1)
    v.recovered.configure()
    source = v.w.author.authors()
    mm = v.w.old.original_worker()
    cfg = v.cfg()
    records = []
    begin = time.perf_counter()
    lock = out / 'RUN.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        for spec in cfg['case_specs']:
            case = spec['case']
            dest = out / 'inference' / case
            dest.mkdir(parents=True, exist_ok=True)
            if (dest / 'COMPLETE.json').exists():
                rec = json.loads((dest / 'COMPLETE.json').read_bytes())
                assert rec['protocol_sha256'] == v.sha(pf) and rec['output_sha256'] == v.sha(dest / 'PROJECTIONS.npz')
                records.append(rec)
                continue
            data = v.load(spec, 'outer')
            data['video_auxiliary'] = data['video8']
            n = data['n']
            x = data['native_x']
            measurement = v.BASE / 'inputs' / case
            mrec = json.loads((measurement / 'COMPLETE.json').read_bytes())
            start = mrec['control_prefix']
            dstart = start + 8
            with np.load(measurement / 'MEASUREMENT_SOURCE.npz', allow_pickle=False) as a:
                raw = {k: a[k].copy() for k in ['raw_o', 'raw_s', 'rank_center', 'rank_scale', 'ids', 'years']}
            arrays = []
            pins = []
            for (root, lookup) in sources:
                row = lookup[case]
                f = root / row['path']
                assert v.sha(f) == row['sha256']
                with np.load(f, allow_pickle=False) as a:
                    arrays.append({k: a[k].copy() for k in a.files})
                pins.append(dict(path=str(f), sha256=row['sha256']))
            assert all((np.allclose(raw['raw_o'][n:], a['baseline_o'], equal_nan=True, atol=1e-07, rtol=0) and np.array_equal(raw['ids'][n:], a['ids']) for a in arrays))
            new_o = np.concatenate([a['new_o'] for a in arrays])
            supported = np.concatenate([a['supported'] for a in arrays])
            realised = np.concatenate([a['realised_dose'] for a in arrays])
            assert new_o.shape == (21, len(x) - n, 8)
            folder = v.OUT / 'runs' / case / 'MM_VIDEO8'
            rec = json.loads((folder / 'COMPLETE.json').read_bytes())
            saved = np.load(folder / 'PREDICTIONS.npz', allow_pickle=False)['predictions']
            centre = torch.tensor(raw['rank_center'], device='cuda', dtype=torch.float32)
            scale = torch.tensor(raw['rank_scale'], device='cuda', dtype=torch.float32)
            s = torch.tensor(raw['raw_s'][n:], device='cuda', dtype=torch.float32)
            seed_delta = []
            proof = []
            tick = time.perf_counter()
            for (i, seed) in enumerate(cfg['seeds']):
                cp = folder / f'CHECKPOINT_{seed}.pt'
                assert v.sha(cp) == rec['refits'][i]['checkpoint_sha256']
                (model, opt, predict) = v.recovered.make_model(data, 'MM', rec['selected']['recipe'], source, mm)
                model.load_state_dict(torch.load(cp, map_location='cpu', weights_only=True)['state_dict'])
                model.eval()
                block = {k: value for (k, value) in data.items() if isinstance(value, torch.Tensor)}
                block['x'] = x
                block['xyz'] = block['xyz'].double()
                (st, dist, anchor) = v.w.old.prepare((block, n, data['relation_sizes']), 'x', (0.5, 0.5), 1.0, mm)

                def evaluate(design):
                    return model.output(design, dist, st, data['context'], data['video_auxiliary'], data['pairs'], data['relation_sizes'], n, anchor, fit=False)[0][n:]
                with torch.no_grad():
                    base = evaluate(x)
                error = float(abs(base.cpu().numpy() - saved[i]).max())
                assert error < 1e-05
                deltas = []
                for k in range(21):
                    o = torch.tensor(new_o[k], device='cuda', dtype=torch.float32)
                    valid = torch.isfinite(o) & torch.isfinite(s)
                    design = x.clone()
                    m = (o + s) / 2
                    d = s - o
                    design[n:, start:start + 8] = torch.where(valid, (m - centre[0]) / scale[0], x[n:, start:start + 8])
                    design[n:, dstart:dstart + 8] = torch.where(valid, (d - centre[1]) / scale[1], x[n:, dstart:dstart + 8])
                    with torch.no_grad():
                        delta = (evaluate(design) - base).cpu().numpy()
                    delta[~supported[k]] = np.nan
                    assert np.isfinite(delta[supported[k]]).all()
                    deltas.append(delta)
                seed_delta.append(deltas)
                proof.append(dict(seed=seed, checkpoint_sha256=v.sha(cp), factual_replay_max_error_pp=error))
                del model, opt, predict
                gc.collect()
                torch.cuda.empty_cache()
            seed_delta = np.asarray(seed_delta)
            file = dest / 'PROJECTIONS.npz'
            np.savez_compressed(file, seed_delta=seed_delta, delta=seed_delta.mean(0), prediction=saved.mean(0), ids=raw['ids'][n:], year=raw['years'][n:], supported=supported, realised_dose=realised)
            rec = dict(case=case, output_sha256=v.sha(file), protocol_sha256=v.sha(pf), inputs=pins, seeds=proof, held_rows=len(x) - n, scenario_forward_calls=63, wall_seconds=time.perf_counter() - tick, new_training=0, health_targets_opened=False)
            v.save(dest / 'COMPLETE.json', rec)
            records.append(rec)
            print(json.dumps(dict(case=case, seconds=rec['wall_seconds'], replay=max((r['factual_replay_max_error_pp'] for r in proof)))), flush=True)
        v.save(out / 'COMPLETE.json', dict(status='complete', cases=records, checkpoint_replays=192, scenario_count=21, protocol_sha256=v.sha(pf), new_health_fits=0, held_health_targets_opened=False, seconds=time.perf_counter() - begin))
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
