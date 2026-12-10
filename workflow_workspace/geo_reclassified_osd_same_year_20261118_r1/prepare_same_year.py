"""Freeze same-year O/S/D development designs before reading the outcome."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT = Path(__file__).resolve().parent
sys.path.insert(0, _release_path('RUNTIME_ROOT', '.'))
import run_geo_citywalk_video_osd_20261113 as osd
import run_geo_v211_d1_common_pair_mm_20261113 as old_inputs
(d1, av, cv) = (osd.d1, osd.av, osd.cv)
RQ2 = old_inputs.RQ2
sys.path.insert(0, str(RQ2 / 'engineering_v210'))
from build_unified_text_semantic_scores_v1 import OBJECTIVE, contrastive
PATH_GSV = OUT.parent / 'main_multidimensional_O_S_D_current_20261104_r1/gsv_objective_same_year_20261118_r1/gsv_same_capture_year_objective_local_only.parquet'
PATH_O = RQ2 / 'tmp/numeric_input_v208_proxy_gsv_os/core_inputs.npz'
PATH_P = RQ2 / 'tmp/v210_unified_text_semantic_proxy_r1/prompt_embeddings.npy'
CHANNELS = tuple((c for c in old_inputs.CHANNELS if c != 'gsv_image'))
GSV_FIELDS = ('gsv_green_blue_visible_share', 'building', 'sky', 'walk_surface')
GSV_O = {'D1': ((0, -1),), 'D2': ((1, 1), (2, -1)), 'D3': ((3, -1),)}
DIMS = tuple(OBJECTIVE)
ARMS = ('OLS', 'GWR', 'GTWR', 'GTNNWR', 'MM', 'MM_no_GTGNN', 'MM_no_GTNNWR', 'MM_no_D', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill')
FILES = OUT / 'FIT_INPUT_LOCAL_ONLY'
SCORING = OUT / 'SCORING_LOCAL_ONLY'

def year_rank(values, years, fit_n):
    result = np.full(values.shape, np.nan)
    for year in np.unique(years):
        subset = years == year
        ref = values[:fit_n][subset[:fit_n] & np.isfinite(values[:fit_n])]
        if len(ref) < 2 or np.ptp(ref) < 1e-12:
            continue
        mask = subset & np.isfinite(values)
        result[mask] = osd.midrank(values[mask], ref)
    return result

def fill_gsv(raw, key, ids, coords, fit_n):
    now = raw[ids].copy()
    codes = np.where(np.isfinite(now).all(1), 1, 0)
    year_2020 = np.array([key[i][1] == 2020 for i in ids])
    lookup = {key[i]: i for i in range(len(key))}
    (prev, nxt) = [raw[[lookup[key[i][0], year, key[i][2]] for i in ids[year_2020]]] for year in (2019, 2021)]
    ii = np.flatnonzero(year_2020)
    (have_prev, have_next) = (np.isfinite(prev).all(1), np.isfinite(nxt).all(1))
    bracket = have_prev & have_next
    now[ii[bracket]] = (prev[bracket] + nxt[bracket]) / 2
    codes[ii[bracket]] = 2
    fit_bracket = bracket & (ii < fit_n)
    if fit_bracket.any():
        half_change = np.median((nxt - prev)[fit_bracket], axis=0) / 2
        prev_only = have_prev & ~have_next
        next_only = have_next & ~have_prev
        now[ii[prev_only]] = np.clip(prev[prev_only] + half_change, 0.0, 1.0)
        now[ii[next_only]] = np.clip(nxt[next_only] - half_change, 0.0, 1.0)
        codes[ii[prev_only | next_only]] = 3
        neighborhood = ii[fit_bracket]
        xyz = coords[ids, :2]
        for i in ii[~(have_prev | have_next)]:
            distance = np.linalg.norm(xyz[i] - xyz[neighborhood], axis=1)
            near = np.argsort(distance, kind='stable')[:8]
            now[i] = np.average(now[neighborhood[near]], weights=1 / np.maximum(distance[near], 1.0), axis=0)
            codes[i] = 4
    return (now, codes)

def get_video():
    manifest = d1.read(av.PACK / 'MANIFEST_NO_PRIVATE_DATA.json')
    path = av.validate_table('GEO_FRAMES', manifest)
    row_map = {r[:-1]: r[-1] for r in av.data_rows(av.ROW_MAP, (*av.TARGET, 'numeric_row'))}
    (candidates, linkage, admitted, _) = cv.get_candidates(path, row_map)
    assert not admitted
    strict = {k: v for (k, v) in candidates.items() if v[1]}
    (records, support, _, catalog_hash) = osd.video_values(manifest, path, strict)
    assert records.keys() == strict.keys()
    return (strict, linkage, records, support, catalog_hash)

def get_platform(fold, ids, mask, prompts, years, n):
    (source, observation, quality) = ({}, {}, {})
    for name in CHANNELS:
        folder = old_inputs.CONTENT / fold
        index = pd.read_parquet(folder / (name + '.index.parquet')).sort_values('numeric_row')
        assert np.array_equal(index.numeric_row, np.arange(8440))
        index = index.iloc[ids]
        vectors = np.load(folder / (name + '.vectors.npy'), mmap_mode='r')[ids]
        ok = index.availability.to_numpy(bool) & ~mask[ids, old_inputs.CHANNELS.index(name)]
        assert np.isfinite(vectors[ok]).all()
        score = contrastive(vectors, prompts)
        score[~ok] = np.nan
        source[name] = np.column_stack([year_rank(v, years, n) for v in score.T])
        observation[name] = np.isfinite(source[name]).any(1)
        quality[name] = np.log1p(index.available_outer_units.to_numpy(float)).clip(0, 8) / 8
    flickr = np.stack([source[k] for k in ('flickr_author_text', 'flickr_comment_text')], axis=-1)
    text = np.column_stack([osd.masked_mean(np.column_stack((source['google_text'][:, j], osd.masked_mean(flickr[:, j])))) for j in range(len(DIMS))])
    context = np.stack([np.c_[np.nan_to_num(source[k] - 0.5, nan=0.0), observation[k] * quality[k], observation[k]] for k in CHANNELS], axis=1)
    return (text, context)

def objective(physical, col, gsv, ids, years, n):
    result = []
    for dim in DIMS:
        stable = osd.masked_mean(np.column_stack([year_rank(physical[ids, col.index(name)] * sign, years, n) for (name, sign) in OBJECTIVE[dim]]))
        if dim in GSV_O:
            street = osd.masked_mean(np.column_stack([year_rank(gsv[:, j] * sign, years, n) for (j, sign) in GSV_O[dim]]))
            stable = osd.masked_mean(np.c_[stable, street])
        result.append(stable)
    return np.column_stack(result)

def video_update(ids, n, o, s, pack):
    (strict, linkage, records, support, _) = pack
    row_side = {int(i): j >= n for (j, i) in enumerate(ids)}
    keep = {k for (k, v) in strict.items() if v[0] in row_side}
    group_side = defaultdict(set)
    for k in keep:
        group_side[linkage[k[0]]].add(row_side[strict[k][0]])
    keep = {k for k in keep if len(group_side[linkage[k[0]]]) == 1}
    (features, present, _, _) = osd.aggregate(records, keep, strict, linkage, ids, support)
    revised = s.copy()
    score = np.full(revised.shape, np.nan)
    for (dim, sources) in osd.FEATURES.items():
        j = DIMS.index(dim)
        base = np.isfinite(o[:, j]) & np.isfinite(s[:, j])
        ref = base & (np.arange(len(ids)) < n)
        pooled = osd.masked_mean(np.column_stack([osd.masked_mean(np.column_stack([osd.calibrate_channel(features[k], ref) for k in names])) for names in sources.values()]))
        use = base & np.isfinite(pooled)
        paired_fit = use & ref
        fit_groups = {linkage[k[0]] for k in keep if strict[k][0] in set(ids[paired_fit])}
        if paired_fit.sum() < 2 or len(fit_groups) < 2 or np.ptp(pooled[paired_fit]) < 1e-12:
            continue
        score[use, j] = np.quantile(s[paired_fit, j], osd.midrank(pooled[use], pooled[paired_fit]))
        revised[use, j] = (s[use, j] + score[use, j]) / 2
    fit_components = {linkage[k[0]] for k in keep if not row_side[strict[k][0]]}
    held_components = {linkage[k[0]] for k in keep if row_side[strict[k][0]]}
    assert not fit_components & held_components
    return (revised, score, present, len(fit_components), len(held_components))

def design(controls, o, s, rec, video_present, n):
    good = np.isfinite(o) & np.isfinite(s)
    (m, d) = ((o + s) / 2, s - o)
    assert np.allclose((m + d / 2)[good], s[good])

    def center(values):
        return np.column_stack([np.nan_to_num(x - (np.nanmean(x[:n]) if np.isfinite(x[:n]).any() else 0)) for x in values.T])
    extra = np.c_[center(m), center(d), good.astype(float), rec == 1, rec == 2, rec == 3, rec == 4, video_present]
    data = np.c_[controls, extra]
    sd = data[:n].std(0)
    data[:, 1:] = (data[:, 1:] - data[:n, 1:].mean(0)) / np.where(sd[1:] > 1e-08, sd[1:], 1.0)
    data[:, 1:] *= sd[1:] > 1e-08
    return (data.astype(np.float32), good)

def build():
    if (OUT / 'FROZEN_DESIGN.json').exists():
        return d1.read(OUT / 'FROZEN_DESIGN.json')
    FILES.mkdir(exist_ok=True)
    (keys, folds) = d1.get_folds()
    key_frame = pd.DataFrame(keys, columns=list(old_inputs.base.KEYS))
    gsv = key_frame.merge(pd.read_parquet(PATH_GSV, columns=[*key_frame.columns, *GSV_FIELDS]), how='left', validate='one_to_one').loc[:, GSV_FIELDS].to_numpy()
    with np.load(PATH_O, allow_pickle=False) as item:
        assert keys == list(zip(item['ids'].astype(str), item['years'], item['vintages'], strict=True))
        col = item['features'].tolist()
        physical = np.where(item['current_available'], item['current'], np.nan)
    prompts = np.load(PATH_P, allow_pickle=False)
    assert prompts.shape == (20, 768)
    cases = [(fold, block, np.asarray(sorted(v)), np.asarray(sorted(blocks[block]))) for (fold, blocks) in sorted(folds.items()) for block in sorted(blocks) for (other, v) in blocks.items() if other != block]
    used = np.unique(np.concatenate([np.r_[c[2], c[3]] for c in cases]))
    coords = old_inputs.spatial_table(keys, used)
    (source_mask, collision, _) = old_inputs.source_masks(keys, cases)
    graph = old_inputs.get_graph(key_frame.assign(numeric_row=np.arange(len(keys))))
    pack = get_video()
    rows = []
    for (i, (fold, block, fit, hold)) in enumerate(cases, 1):
        assert not {keys[j][0] for j in fit} & {keys[j][0] for j in hold}
        (ids, n) = (np.r_[fit, hold], len(fit))
        years = coords[ids, 2].astype(int)
        direct = gsv[ids]
        (assigned, codes) = fill_gsv(gsv, keys, ids, coords, n)
        plain_codes = np.where(np.isfinite(direct).all(1), 1, 0)
        (subjective, context) = get_platform(fold, ids, source_mask[fold], prompts, years, n)
        objective_main = objective(physical, col, assigned, ids, years, n)
        objective_unfilled = objective(physical, col, direct, ids, years, n)
        (s_video, ranked_video, covered, nfit_video, nhold_video) = video_update(ids, n, objective_main, subjective, pack)
        s_unfilled = video_update(ids, n, objective_unfilled, subjective, pack)[0]
        ses = physical[ids][:, [j for (j, name) in enumerate(col) if name.startswith('ses__')]]
        assert ses.shape[1] == 13
        median = np.array([np.nanmedian(v) if np.isfinite(v).any() else 0.0 for v in ses[:n].T])
        ses = np.where(np.isfinite(ses), ses, median)
        controls = np.c_[np.ones(len(ids)), years[:, None] == np.unique(years[:n])[1:], ses]
        (x, supported) = design(controls, objective_main, s_video, codes, covered, n)
        (cov, _) = design(controls, objective_main, subjective, codes, covered, n)
        (no_video, _) = design(controls, objective_main, subjective, codes, np.zeros_like(covered), n)
        (no_fill, _) = design(controls, objective_unfilled, s_unfilled, plain_codes, covered, n)
        no_d = x.copy()
        no_d[:, controls.shape[1] + len(DIMS):controls.shape[1] + 2 * len(DIMS)] = 0
        mapping = np.full(len(keys), -1, dtype=np.int32)
        mapping[ids] = np.arange(len(ids))
        relations = []
        for (edge, weight) in graph[:4]:
            (dst, sender) = mapping[edge]
            ok = (dst >= 0) & (sender >= 0) & (sender < n)
            relations.append((dst[ok], sender[ok], weight[ok]))
        pairs = np.column_stack([np.concatenate(arr) for arr in zip(*relations, strict=True)])
        size = np.array([len(a[0]) for a in relations], dtype=np.int32)
        name = f'C{i:02d}'
        path = FILES / (name + '.npz')
        changed = np.isfinite(ranked_video).any(1)
        np.savez_compressed(path, x=x, x_coverage=cov, x_no_video=no_video, x_no_fill=no_fill, x_no_d=no_d, xyz=coords[ids], context=context.astype(np.float32), covered=covered, pairs=pairs.astype(np.float32), relation_sizes=size, video_changed=changed, video_rank=np.nan_to_num(ranked_video - 0.5).astype(np.float32), n=np.array(n))
        rows.append(dict(case=name, fold=fold, block=block, fit_n=n, held_n=len(hold), ids=ids.tolist(), fit_2020={str(c): int(((codes[:n] == c) & (years[:n] == 2020)).sum()) for c in range(5)}, held_2020={str(c): int(((codes[n:] == c) & (years[n:] == 2020)).sum()) for c in range(5)}, fit_video_components=nfit_video, held_video_components=nhold_video, fit_video=int(changed[:n].sum()), held_video=int(changed[n:].sum()), fit_dimension_support=supported[:n].sum(0).tolist(), held_dimension_support=supported[n:].sum(0).tolist(), sha256=d1.digest(path)))
    video_held = {i for row in rows for (i, observed) in zip(row['ids'][row['fit_n']:], np.load(FILES / (row['case'] + '.npz'))['video_changed'][row['fit_n']:], strict=True) if observed}
    frozen = dict(at=datetime.now().astimezone().isoformat(), proxy_analysis=True, formal=False, original_val_rows=0, outer_test_rows=0, outcomes_during_freeze=0, arms=ARMS, dimensions=DIMS, platform_channels=CHANNELS, case_count=len(rows), unique_held_video_rows=len(video_held), collision=collision, design_files=rows, source_hashes={str(p.name): d1.digest(p) for p in (PATH_GSV, PATH_P, PATH_O, d1.MAP, d1.ROLES, Path(__file__))}, video_catalog_sha256=pack[-1], protocol='Same-year tract spatial evaluation in 64 original TRAIN block directions. Endpoint GSV midpoint if bracketed; one-sided paired FIT median change, then FIT-only 8-neighbor inverse-distance fallback. Source-specific yearly empirical FIT ranks. Google/Flickr text equal-platform proxy, YouTube six-dimensional uploader-context sensitivity via 50% paired FIT percentile blend; whole source component embargo. Matched held samples. RMSE primary and MAE secondary in percentage points. Fixed 24 AdamW updates, seed by fold; GWR and GTWR bandwidths selected on geographic thirds within fitted block. All neural training CUDA.')
    d1.write(OUT / 'FROZEN_DESIGN.json', frozen)
    print(f'Frozen {len(rows)} blocks; held-video unique {len(video_held)}', flush=True)
    return frozen

def pack_for_training(plan):
    (keys, _) = d1.get_folds()
    used = np.unique(np.concatenate([r['ids'] for r in plan['design_files']]))
    target = d1.load_y(keys, used)
    SCORING.mkdir(exist_ok=True)
    files = []
    for row in plan['design_files']:
        (name, n, ids) = (row['case'], row['fit_n'], np.array(row['ids']))
        source = FILES / (name + '.npz')
        assert d1.digest(source) == row['sha256']
        with np.load(source, allow_pickle=False) as loaded:
            data = dict(loaded)
        np.savez_compressed(FILES / (name + '_fit.npz'), **data, y_fit=target[ids[:n]].astype(np.float32))
        np.save(SCORING / (name + '.npy'), target[ids[n:]], allow_pickle=False)
        files.append(dict(case=name, sha256=d1.digest(FILES / (name + '_fit.npz'))))
    d1.write(OUT / 'FIT_MANIFEST.json', dict(plan_sha256=d1.digest(OUT / 'FROZEN_DESIGN.json'), files=files))
if __name__ == '__main__':
    pack_for_training(build())
