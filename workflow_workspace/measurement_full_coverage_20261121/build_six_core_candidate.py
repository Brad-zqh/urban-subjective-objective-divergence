"""Build source-recovered six-core designs; keep every original geographic row.

This is an outcome-blind input candidate. Neither active benchmark inputs nor
old checkpoints/manuscript are changed. Raw AV auxiliaries stay separate from S.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import argparse, json, sys, time
import numpy as np, pandas as pd
import recover_source_group_measurements as r
sys.path.insert(0, str(r.OLD))
import prepare_same_year as p
OUT = r.R / 'six_core_candidate'
OUT.mkdir(exist_ok=True)
CORE = ['D1', 'D2', 'D3', 'D4', 'D6', 'D8']
IDX = [p.DIMS.index(dim) for dim in CORE]

def inputs():
    outer = json.loads((r.OLD / 'FROZEN_DESIGN.json').read_bytes())
    inner = json.loads((r.OLD / 'nested_refinement/FROZEN_DESIGN.json').read_bytes())
    with np.load(p.PATH_O, allow_pickle=False) as a:
        keys = list(zip(a['ids'].astype(str), a['years'].astype(int), a['vintages'].astype(int)))
        physical = np.where(a['current_available'], a['current'], np.nan)
        columns = a['features'].tolist()
    frame = pd.DataFrame(keys, columns=list(p.old_inputs.base.KEYS))
    gsv = frame.merge(pd.read_parquet(p.PATH_GSV, columns=[*frame.columns, *p.GSV_FIELDS]), how='left', validate='one_to_one').loc[:, p.GSV_FIELDS].to_numpy()
    coords = np.full((len(keys), 3), np.nan)
    for spec in outer['design_files']:
        with np.load(r.OLD / 'nested_refinement/FIT_INPUT_LOCAL_ONLY' / f"{spec['case']}_fit.npz", allow_pickle=False) as a:
            xyz = a['xyz']
        existing = coords[spec['ids']]
        common = np.isfinite(existing).all(1)
        assert np.array_equal(existing[common], xyz[common])
        coords[spec['ids']] = xyz
    assert np.isfinite(coords).all()
    return (outer, inner, keys, physical, columns, gsv, coords)

def design(controls, o, s, codes, covered, n):
    valid = np.isfinite(o) & np.isfinite(s)
    m = (o + s) / 2
    d = s - o
    assert np.allclose((m - d / 2)[valid], o[valid]) and np.allclose((m + d / 2)[valid], s[valid])
    means = []
    scales = []
    features = []
    for values in [m, d]:
        finite = np.isfinite(values[:n])
        count = finite.sum(0)
        mu = np.divide(np.nansum(values[:n], axis=0), count, out=np.zeros(len(CORE)), where=count > 0)
        filled = np.nan_to_num(values - mu, nan=0.0)
        sd = filled[:n].std(0)
        z = filled / np.where(sd > 1e-08, sd, 1)
        z[:, sd <= 1e-08] = 0
        means.append(mu)
        scales.append(np.where(sd > 1e-08, sd, 1))
        features.append(z)
    extra = np.c_[valid.astype(float), codes == 1, codes == 2, codes == 3, codes == 4, covered]
    mean = extra[:n].mean(0)
    sd = extra[:n].std(0)
    extra = (extra - mean) / np.where(sd > 1e-08, sd, 1)
    extra[:, sd <= 1e-08] = 0
    result = np.column_stack([controls, *features, extra]).astype(np.float32)
    assert np.isfinite(result).all()
    return (result, dict(raw_o=o, raw_s=s, raw_m=m, raw_d=d, pair_valid=valid, rank_center=np.array(means), rank_scale=np.array(scales)))

def build(spec, is_inner, source):
    (outer, inner, keys, physical, columns, gsv, coords) = source
    name = spec['case']
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    complete = dest / 'COMPLETE.json'
    if complete.exists():
        rec = json.loads(complete.read_bytes())
        assert r.sha(dest / 'MODEL_DESIGN.npz') == rec['model_design_sha256']
        return rec
    ids = np.array(spec['ids'])
    n = spec['fit_n']
    years = coords[ids, 2].astype(int)
    semantic = r.R / ('recovered_inner' if is_inner else 'recovered') / name
    receipt = json.loads((semantic / 'COMPLETE.json').read_bytes())
    assert receipt['health_targets_opened' if is_inner else 'health_target_opened'] is False
    if is_inner:
        assert receipt['remaining_cross_inner_source_groups'] == receipt['remaining_forbidden_outer_groups'] == 0
    else:
        assert receipt['remaining_cross_side_source_groups'] == 0
    file = semantic / ('SEMANTIC_SOURCE_SCORES.npz' if is_inner else 'SEMANTIC_MEASUREMENT.npz')
    if is_inner:
        assert r.sha(file) == receipt['semantic_scores_sha256']
    with np.load(file, allow_pickle=False) as a:
        assert np.array_equal(a['ids'], ids) and int(a['fit_n']) == n
        subjective = a['within_year_TRAIN'][:, IDX]
        channel = {ch: r.rank(a[f'raw_score_{ch}'], years, n, True) for ch in r.CHANNELS}
        if not is_inner:
            prompts = np.load(r.PROMPTS, allow_pickle=False)
            for row in receipt['channels']:
                ch = row['channel']
                vp = semantic / f'{ch}.vectors.npy'
                assert r.sha(vp) == row['output_vectors_sha256']
                vectors = np.load(vp, allow_pickle=False, mmap_mode='r')
                replayed = r.contrastive(vectors[ids], prompts)
                assert np.allclose(replayed, a[f'raw_score_{ch}'], equal_nan=True, rtol=0, atol=1e-07)
    original = r.OLD / 'nested_refinement/FIT_INPUT_LOCAL_ONLY' / f'{name}_fit.npz'
    with np.load(original, allow_pickle=False) as a:
        old_x = a['x']
        prefix = old_x.shape[1] - 35
        controls = old_x[:, :prefix].copy()
        ctx = a['context'].copy()
        pairs = a['pairs'].copy()
        sizes = a['relation_sizes'].copy()
        assert int(a['n']) == n and np.array_equal(a['xyz'], coords[ids])
    (assigned, codes) = p.fill_gsv(gsv, keys, ids, coords, n)
    objective = p.objective(physical, columns, assigned, ids, years, n)[:, IDX]
    objective_direct = p.objective(physical, columns, gsv[ids], ids, years, n)[:, IDX]
    direct_codes = np.where(np.isfinite(gsv[ids]).all(1), 1, 0)
    if not is_inner:
        with np.load(r.OLD / 'interpretation/FIT_INPUT_LOCAL_ONLY' / f'{name}_fit.npz', allow_pickle=False) as a:
            reference = a['raw_o'][:, IDX]
        assert np.allclose(objective, reference, equal_nan=True, atol=1e-07, rtol=0), 'Unexpected objective change.'
    avfile = r.R / 'raw_av_auxiliary' / f'{name}.npz'
    avcomplete = json.loads((r.R / 'raw_av_auxiliary/COMPLETE.json').read_bytes())
    avrec = next((row for row in avcomplete['rows'] if row['case'] == name))
    assert r.sha(avfile) == avrec['sha256']
    with np.load(avfile, allow_pickle=False) as a:
        assert np.array_equal(a['ids'], ids) and int(a['n']) == n
        covered = a['covered']
        av = a['model_input']
        av_fields = a['fields']
    ctx[:, :, [j for j in range(10) if j not in IDX]] = 0
    for ch in r.CHANNELS:
        position = p.CHANNELS.index(ch)
        index = pd.read_parquet(semantic / f'{ch}.index.parquet').set_index('numeric_row').loc[ids]
        score = channel[ch][:, IDX]
        observed = np.isfinite(score).any(1)
        quality = np.log1p(index.available_outer_units.to_numpy(float)).clip(0, 8) / 8
        ctx[:, position, :] = 0
        ctx[:, position, IDX] = np.nan_to_num(score - 0.5, nan=0)
        ctx[:, position, 10] = observed * quality
        ctx[:, position, 11] = observed
    (x, measure) = design(controls, objective, subjective, codes, covered, n)
    (no_video, _) = design(controls, objective, subjective, codes, np.zeros_like(covered), n)
    (no_fill, unfilled) = design(controls, objective_direct, subjective, direct_codes, covered, n)
    no_d = x.copy()
    no_d[:, prefix + len(CORE):prefix + 2 * len(CORE)] = 0
    file_out = dest / 'MODEL_DESIGN.npz'
    np.savez_compressed(file_out, x=x, x_coverage=x.copy(), x_no_video=no_video, x_no_fill=no_fill, x_no_d=no_d, xyz=coords[ids], context=ctx.astype(np.float32), pairs=pairs, relation_sizes=sizes, n=np.array(n), covered=covered, video_auxiliary=av.astype(np.float32))
    np.savez_compressed(dest / 'MEASUREMENT_SOURCE.npz', ids=ids, n=np.array(n), years=years, dimensions=np.array(CORE), **measure, unfilled_o=objective_direct, unfilled_pair_valid=unfilled['pair_valid'], gsv_provenance=codes, video_auxiliary_fields=av_fields)
    rec = dict(case=name, inner=is_inner, n_fit=n, n_held=len(ids) - n, model_columns=x.shape[1], control_prefix=prefix, video_input_width=av.shape[1], fit_complete_core=int(measure['pair_valid'][:n].all(1).sum()), held_complete_core=int(measure['pair_valid'][n:].all(1).sum()), held_pair_support=measure['pair_valid'][n:].sum(0).tolist(), model_design_sha256=r.sha(file_out), measurement_source_sha256=r.sha(dest / 'MEASUREMENT_SOURCE.npz'), semantic_source_sha256=r.sha(file), source_embargo_receipt_sha256=r.sha(semantic / 'COMPLETE.json'), old_design_sha256=r.sha(original), av_auxiliary_sha256=r.sha(avfile), health_targets_opened=False, old_model_inputs_overwritten=False, coefficients_or_predictions_computed=False)
    r.write(complete, rec)
    print(json.dumps({k: rec[k] for k in ['case', 'n_fit', 'n_held', 'held_complete_core', 'video_input_width']}), flush=True)
    return rec

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case')
    args = parser.parse_args()
    started = time.perf_counter()
    protocol = dict(dimensions=CORE, dimension_selection='Six common source-supported dimensions selected for coverage without opening health targets.', percentile_reference='Existing within-year TRAIN empirical ranks, source-specific then equal Google/Flickr pooling. Fixed pooled-TRAIN alternative remains separate, not outcome-selected.', retained_samples='All original fit/held rows for all64directions, no complete-case deletion.', missing_policy='Original NaN O/S preserved in source data. Center-coded unavailable numeric inputs have explicit per-dimension pair flags; no fabricated subjective observations.', video='25 raw AV/title fields plus availability flags in separate51-column auxiliary branch; no addition to S, no calibrated-resident perception interpretation.', context='Recovered text score channels. Existing two image channels retain original masks. Removed dimensions masked in every context channel.', controls='Exactly existing standardized controls; O/S/source recovery changes only declared environmental and AV inputs.', graph='Original frozen provisional relation inputs preserved for proxy analysis, no fabricated transit or annual-native-graph claim.', source_outer_sha256=r.sha(r.OLD / 'FROZEN_DESIGN.json'), source_inner_sha256=r.sha(r.OLD / 'nested_refinement/FROZEN_DESIGN.json'), source_objective_sha256=r.sha(p.PATH_O), source_gsv_sha256=r.sha(p.PATH_GSV), raw_av_protocol_sha256=r.sha(r.R / 'raw_av_auxiliary/FROZEN_PROTOCOL.json'), code_sha256=r.sha(__file__), health_targets_opened=False, original_VAL_TEST_unchanged=True, formal=False, proxy_analysis=True, status='Candidate measurement/model design; new branch admission and full matched fitting required before manuscript adoption.')
    file = OUT / 'FROZEN_PROTOCOL.json'
    if file.exists():
        previous = json.loads(file.read_bytes())
        if previous != protocol:
            assert {k: v for (k, v) in previous.items() if k != 'code_sha256'} == {k: v for (k, v) in protocol.items() if k != 'code_sha256'}
            assert not list(OUT.glob('*/COMPLETE.json')) and (not (OUT / 'COMPLETE.json').exists())
            r.write(OUT / 'PRE_EXECUTION_SOFTWARE_AMENDMENT.json', dict(previous_protocol_sha256=r.sha(file), previous_code_sha256=previous['code_sha256'], new_code_sha256=protocol['code_sha256'], reason='Outer recovery receipt hashes source vectors, not derived score archive; independently replay their exact prompt projections before new input build. No candidate had completed.', health_targets_opened=False))
            r.write(file, protocol)
    else:
        r.write(file, protocol)
    source = inputs()
    records = []
    for spec in source[0]['design_files']:
        if args.case and spec['case'] != args.case:
            continue
        records.append(build(spec, False, source))
    for spec in source[1]['records']:
        if not spec['case'].endswith('_I1') or (args.case and spec['outer'] != args.case):
            continue
        records.append(build(spec, True, source))
    if not args.case:
        assert len(records) == 128
        r.write(OUT / 'COMPLETE.json', dict(status='complete', designs=128, outer=64, inner=64, records=records, health_targets_opened=False, new_model_training_completed=False, manuscript_updated=False, protocol_sha256=r.sha(OUT / 'FROZEN_PROTOCOL.json'), seconds=time.perf_counter() - started))
if __name__ == '__main__':
    main()
