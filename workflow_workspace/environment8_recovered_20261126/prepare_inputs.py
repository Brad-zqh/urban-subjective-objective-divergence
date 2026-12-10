"""Outcome-blind eight-domain input upgrade, with genuinely eight-domain context.

All six original constructs/controls and all split memberships stay exact.
Heat uses the declared moderate observation support; traffic uses the recovered
calendar-year regional source. Video remains the independent AV51 branch.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parent
G = R.parent
BASE = G / 'measurement_full_coverage_20261121'
SIX = BASE / 'six_core_candidate'
EXT = G / 'journal_quality_revision_20261124/environment_extension'
REC = G / 'dimension_recovery_20261126'
OLD = G / 'geo_reclassified_osd_same_year_20261118_r1'
sys.path.insert(0, str(BASE))
import recover_source_group_measurements as recover
sys.path.insert(0, str(OLD))
import prepare_same_year as previous
DIMENSIONS = ['D1', 'D2', 'D3', 'D4', 'D6', 'D7', 'D8', 'D10']
NAMES = ['Green-blue space', 'Density / openness', 'Walking access', 'Safety / disorder', 'Activity opportunity', 'Surface heat proxy', 'Air quality', 'Regional traffic conditions']
SLOTS = [previous.DIMS.index(d) for d in DIMENSIONS]
CORE = [0, 1, 2, 3, 4, 6]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')

def design(controls, o, s, codes, covered, n):
    valid = np.isfinite(o) & np.isfinite(s)
    m = np.where(valid, (o + s) / 2, np.nan)
    d = np.where(valid, s - o, np.nan)
    features = []
    means = []
    scales = []
    for values in [m, d]:
        count = np.isfinite(values[:n]).sum(0)
        mu = np.divide(np.nansum(values[:n], axis=0), count, out=np.zeros(8), where=count > 0)
        filled = np.where(np.isfinite(values), values - mu, 0.0)
        sd = filled[:n].std(0)
        z = filled / np.where(sd > 1e-08, sd, 1.0)
        z[:, sd <= 1e-08] = 0.0
        features.append(z)
        means.append(mu)
        scales.append(np.where(sd > 1e-08, sd, 1.0))
    extra = np.c_[valid.astype(float), codes == 1, codes == 2, codes == 3, codes == 4, covered]
    mean = extra[:n].mean(0)
    sd = extra[:n].std(0)
    extra = (extra - mean) / np.where(sd > 1e-08, sd, 1.0)
    extra[:, sd <= 1e-08] = 0.0
    x = np.column_stack([controls, *features, extra]).astype('float32')
    assert np.isfinite(x).all()
    return (x, dict(raw_o=o, raw_s=s, raw_m=m, raw_d=d, pair_valid=valid, rank_center=np.array(means), rank_scale=np.array(scales)))

def heat_objective(values, years, n):
    ranks = np.c_[previous.year_rank(values[:, 0], years, n), previous.year_rank(values[:, 1], years, n)]
    count = np.isfinite(ranks).sum(1)
    return np.divide(np.nansum(ranks, axis=1), count, out=np.full(len(values), np.nan), where=count > 0)

def main():
    R.mkdir(exist_ok=True)
    inputs = R / 'inputs'
    inputs.mkdir(exist_ok=True)
    old_config = G / 'gnnwr_recovered_core_benchmark_20261121/FROZEN_MATCHED_SERIES.json'
    plan = json.loads(old_config.read_bytes())
    quality = json.loads((REC / 'INDEPENDENT_RECOVERY_VERIFICATION.json').read_bytes())
    assert quality['status'] == 'passed_independent_source_and_native_accounting'
    protocol = dict(version='environment8_recovered_20261126', scientific_question='How do eight source-supported environmental perception-condition gaps relate to mental-health burden across place, time and community attributes?', dimensions=DIMENSIONS, dimension_names=NAMES, choice_basis='Author accepted89.9%potential paired coverage before new outer scoring; environmental breadth, not health-outcome-based feature selection', heat='Moderate Landsat support >=2scenes,50pixel observations,valid fraction>=.30; same-year fitting-reference component ranks. Internal scene instability retained.', traffic='Coarse official regional inverse mean speed;2018nonoverlapping legacy/modern source recovery; source-era retained; no street-level exposure claim', sanitation='Recovered administrative report burden remains separately documented context, not added as physical cleanliness-gap score', noise='Benchmark supplementary only; no annual interpolation', source_context='Original five source channels with8active environmental slots. Original image-channel exclusions retained; recovered text scores ranked only on fitting data.', video='Existing independent51-column content/availability input; no change to subjective measurements', sample='Same64outer and64I1 membership, all8440native rows; no complete-case filtering', missing='Retain rawNA; fitting-only centred placeholders with explicit per-domain pair flags; fit-flat inputs disabled', comparison='Same15methods,64directions,3recipes,384epochcap,3seeds and finite-checkpoint policy as recovered six-core benchmark; fresh models, no old checkpoint adoption', primary_metric='RMSE in percentage points to retain sensitivity to large burden errors; MAE,R2,bias and all-direction distributions accompany it', original_VAL_TEST_unchanged=True, health_targets_read_in_preparation=False, proxy_analysis=True, formal=False, source_hashes={str(p): sha(p) for p in [old_config, REC / 'INDEPENDENT_RECOVERY_VERIFICATION.json', REC / 'TRAFFIC_REGION_NATIVE_TRACT_YEAR.csv', EXT / 'OBJECTIVE_RECOVERY_CANDIDATES_V1.csv', Path(__file__)]})
    target = R / 'FROZEN_MEASUREMENT_PROTOCOL.json'
    if target.exists():
        assert json.loads(target.read_bytes()) == protocol
    else:
        write(target, protocol)
    physical = pd.read_csv(EXT / 'OBJECTIVE_RECOVERY_CANDIDATES_V1.csv').sort_values('numeric_row')
    traffic = pd.read_csv(REC / 'TRAFFIC_REGION_NATIVE_TRACT_YEAR.csv').sort_values('numeric_row')
    assert np.array_equal(physical.numeric_row, np.arange(8440)) and np.array_equal(traffic.numeric_row, np.arange(8440))
    with np.load(previous.PATH_O, allow_pickle=False) as a:
        native_year = a['years'].astype(int)
        dtype = a['current'].dtype
    assert np.array_equal(native_year, physical.health_reference_year) and np.array_equal(native_year, traffic.year)
    heat = physical[['d7_lst_summer_mean_c', 'd7_lst_summer_p90_c']].to_numpy().astype(dtype)
    heat[~physical.d7_s2_moderate.to_numpy(bool)] = np.nan
    inverse = traffic.inverse_speed.where(traffic.engineering_eligible).to_numpy().astype(dtype)
    records = []
    native_support = np.zeros((8440, 8), bool)
    for spec in plan['case_specs']:
        for which in ['outer', 'inner']:
            name = spec['case'] + ('_I1' if which == 'inner' else '')
            dest = inputs / name
            dest.mkdir(exist_ok=True)
            with np.load(SIX / name / 'MODEL_DESIGN.npz', allow_pickle=False) as a:
                values = {k: a[k].copy() for k in a.files}
            with np.load(SIX / name / 'MEASUREMENT_SOURCE.npz', allow_pickle=False) as a:
                sixraw = {k: a[k].copy() for k in a.files}
            with np.load(EXT / 'measurements' / name / 'MEASUREMENT_CANDIDATE.npz', allow_pickle=False) as a:
                raw = {k: a[k].copy() for k in a.files}
            ids = raw['ids'].astype(int)
            n = int(raw['fit_n'])
            years = raw['years']
            assert n == int(values['n']) and np.array_equal(years, values['xyz'][:, 2])
            o = raw['raw_o'].copy()
            s = raw['raw_s'].copy()
            o[:, 5] = heat_objective(heat[ids], years, n)
            o[:, 7] = previous.year_rank(inverse[ids], years, n)
            o_direct = o.copy()
            o_direct[:, CORE] = sixraw['unfilled_o']
            meta = json.loads((SIX / name / 'COMPLETE.json').read_bytes())
            prefix = int(meta['control_prefix'])
            codes = sixraw['gsv_provenance']
            direct_codes = (codes == 1).astype(int)
            covered = values['covered']
            (x, measure) = design(values['x'][:, :prefix], o, s, codes, covered, n)
            (x_no_video, _) = design(values['x'][:, :prefix], o, s, codes, np.zeros_like(covered), n)
            (x_no_fill, _) = design(values['x'][:, :prefix], o_direct, s, direct_codes, covered, n)
            x_no_d = x.copy()
            x_no_d[:, prefix + 8:prefix + 16] = 0
            for key in ['raw_o', 'raw_s', 'raw_m', 'raw_d', 'pair_valid']:
                np.testing.assert_allclose(measure[key][:, CORE], sixraw[key], rtol=0, atol=0, equal_nan=True)
            existing_columns = list(range(prefix)) + [prefix + i for i in CORE] + [prefix + 8 + i for i in CORE] + [prefix + 16 + i for i in CORE] + list(range(prefix + 24, x.shape[1]))
            np.testing.assert_array_equal(x[:, existing_columns], values['x'])
            np.testing.assert_array_equal(x_no_fill[:, existing_columns], values['x_no_fill'])
            sem = BASE / ('recovered_inner' if which == 'inner' else 'recovered') / name
            receipt = json.loads((sem / 'COMPLETE.json').read_bytes())
            if which == 'inner':
                assert receipt['remaining_cross_inner_source_groups'] == receipt['remaining_forbidden_outer_groups'] == 0
            else:
                assert receipt['remaining_cross_side_source_groups'] == 0
            sourcefile = sem / ('SEMANTIC_SOURCE_SCORES.npz' if which == 'inner' else 'SEMANTIC_MEASUREMENT.npz')
            with np.load(OLD / 'nested_refinement/FIT_INPUT_LOCAL_ONLY' / f'{name}_fit.npz', allow_pickle=False) as a:
                context = a['context'].copy()
            context[:, :, [j for j in range(10) if j not in SLOTS]] = 0
            with np.load(sourcefile, allow_pickle=False) as a:
                assert np.array_equal(a['ids'], ids)
                for ch in recover.CHANNELS:
                    index = previous.CHANNELS.index(ch)
                    score = recover.rank(a[f'raw_score_{ch}'], years, n, True)[:, SLOTS]
                    observed = np.isfinite(score).any(1)
                    table = pd.read_parquet(sem / f'{ch}.index.parquet').set_index('numeric_row').loc[ids]
                    q = np.log1p(table.available_outer_units.to_numpy(float)).clip(0, 8) / 8
                    context[:, index, :] = 0
                    context[:, index, SLOTS] = np.nan_to_num(score - 0.5, nan=0)
                    context[:, index, 10] = observed * q
                    context[:, index, 11] = observed
            np.testing.assert_array_equal(context[:, :, [0, 1, 2, 3, 5, 7]], values['context'][:, :, [0, 1, 2, 3, 5, 7]])
            context = context.astype('float32')
            np.savez_compressed(dest / 'MODEL_DESIGN.npz', **dict(values, x=x, x_coverage=x.copy(), x_no_d=x_no_d, x_no_video=x_no_video, x_no_fill=x_no_fill, context=context))
            np.savez_compressed(dest / 'MEASUREMENT_SOURCE.npz', ids=ids, n=np.array(n), years=years, dimensions=np.array(DIMENSIONS), **measure, unfilled_o=o_direct, unfilled_pair_valid=np.isfinite(o_direct) & np.isfinite(s), gsv_provenance=codes, video_auxiliary_fields=sixraw['video_auxiliary_fields'], traffic_source_era=traffic.source_era.to_numpy(str)[ids])
            rec = dict(case=name, inner=which == 'inner', fit_n=n, held_n=len(ids) - n, model_columns=x.shape[1], control_prefix=prefix, model_design_sha256=sha(dest / 'MODEL_DESIGN.npz'), measurement_source_sha256=sha(dest / 'MEASUREMENT_SOURCE.npz'), six_core_numeric_columns_exact=True, six_core_measurements_exact=True, original_source_core_slots_exact=True, AV51_and_graphs_exact=True, active_source_slots=SLOTS, added_context_nonzero_counts=[int(np.count_nonzero(context[:, :, j])) for j in [6, 9]], fit_pair_counts=measure['pair_valid'][:n].sum(0).tolist(), held_pair_counts=measure['pair_valid'][n:].sum(0).tolist(), subjective_source_sha256=sha(sourcefile), source_embargo_receipt_sha256=sha(sem / 'COMPLETE.json'), health_targets_opened=False)
            write(dest / 'COMPLETE.json', rec)
            records.append(rec)
            if which == 'outer':
                native_support[ids[n:]] |= measure['pair_valid'][n:]
    assert len(records) == 128
    actual = int(native_support.all(1).sum())
    assert actual == 7584, (actual, 'Potential and actual held supports differ')
    write(inputs / 'COMPLETE.json', dict(status='complete', records=records, dimensions=DIMENSIONS, native_rows=8440, all8_complete=actual, health_targets_opened=False))
    write(inputs / 'INDEPENDENT_INPUT_AUDIT.json', dict(status='passed', designs=128, original_receipt_sha256=sha(inputs / 'COMPLETE.json'), six_core_numeric_and_raw_exact=True, eight_source_context_active=True, AV51_and_graphs_unchanged=True, all8_complete=actual, health_targets_opened=False, scope='Exhaustive structural/input comparisons in preparation; cold independent audit required before scoring'))
    print(json.dumps(dict(designs=128, active_dimensions=8, source_context_dimensions=8, paired_native_rows=actual, native_rows=8440, health_targets_opened=False)))
if __name__ == '__main__':
    main()
