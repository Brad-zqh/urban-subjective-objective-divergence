"""Re-pool only source groups affected by a new split; no health targets.

Original outer-fold exclusions are immutable. A content family/hash must not
cross the current fit/held split through any of the three text channels. Other
legal contents in the same tract/year remain usable. Unaffected rows reuse the
verified original fold cache; changed rows use its identical hierarchical pool.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from collections import defaultdict
from itertools import groupby
from functools import lru_cache
import argparse, gc, hashlib, json, sqlite3, sys, time
import numpy as np, pandas as pd, psutil
R = Path(__file__).resolve().parent
MODEL = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model'))
OLD = R.parent / 'geo_reclassified_osd_same_year_20261118_r1'
sys.path.insert(0, str(MODEL / 'engineering_v207'))
import run_fold_content_reaggregation_r1 as pool
sys.path.insert(0, str(MODEL / 'engineering_v210'))
from build_unified_text_semantic_scores_v1 import contrastive
CHANNELS = ['google_text', 'flickr_author_text', 'flickr_comment_text']
PROMPTS = MODEL / 'tmp/v210_unified_text_semantic_proxy_r1/prompt_embeddings.npy'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda : f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def write(p, v):
    q = p.with_suffix(p.suffix + '.tmp')
    q.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf8')
    q.replace(p)

def midrank(values, ref):
    s = np.sort(ref)
    return (np.searchsorted(s, values, 'left') + np.searchsorted(s, values, 'right')) / (2 * len(s))

def rank(scores, years, n, by_year):
    out = np.full_like(scores, np.nan)
    for j in range(scores.shape[1]):
        for year in np.unique(years) if by_year else [None]:
            subset = np.ones(len(years), bool) if year is None else years == year
            ref = scores[:n, j][subset[:n] & np.isfinite(scores[:n, j])]
            if len(ref) < 2 or np.ptp(ref) < 1e-12:
                continue
            use = subset & np.isfinite(scores[:, j])
            out[use, j] = midrank(scores[use, j], ref)
    return out

def average(x, axis=0):
    x = np.asarray(x)
    count = np.isfinite(x).sum(axis)
    return np.nansum(x, axis) / np.where(count, count, np.nan)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', default='C01')
    args = ap.parse_args()
    plan = json.loads((OLD / 'FROZEN_DESIGN.json').read_bytes())
    spec = next((c for c in plan['design_files'] if c['case'] == args.case))
    out = R / 'recovered' / args.case
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'COMPLETE.json').exists():
        print('Already complete; preserved')
        return
    start = time.perf_counter()
    ids = np.array(spec['ids'])
    n = spec['fit_n']
    roles = np.full(8440, -1, dtype='int8')
    roles[ids[:n]] = 0
    roles[ids[n:]] = 1
    with sqlite3.connect(pool.FOLD_DB.as_uri() + '?mode=ro', uri=True) as c:
        blocked = set(c.execute('SELECT DISTINCT family,content_sha256,channel FROM excluded_memberships WHERE fold_id=?', (spec['fold'],)))
    remove = defaultdict(set)
    changed = defaultdict(set)
    legal_counts = np.zeros((8440, 3), int)
    conflicts = []
    with sqlite3.connect(pool.MEMBERSHIP_DB.as_uri() + '?mode=ro', uri=True) as c:
        for ((family, digest), it) in groupby(c.execute('SELECT family,content_sha256,numeric_row,channel FROM membership WHERE channel IN (?,?,?) ORDER BY family,content_sha256', CHANNELS), key=lambda z: z[:2]):
            legal = [v for v in it if (family, digest, v[3]) not in blocked and roles[v[2]] >= 0]
            sides = {int(roles[v[2]]) for v in legal}
            if len(sides) > 1:
                conflicts.append((family, digest))
                for (_, _, row, ch) in legal:
                    remove[ch].add(digest)
                    changed[ch].add(row)
            else:
                for (_, _, row, ch) in legal:
                    legal_counts[row, CHANNELS.index(ch)] += 1
    violations = 0
    with sqlite3.connect(pool.MEMBERSHIP_DB.as_uri() + '?mode=ro', uri=True) as c:
        for ((family, digest), it) in groupby(c.execute('SELECT family,content_sha256,numeric_row,channel FROM membership WHERE channel IN (?,?,?) ORDER BY family,content_sha256', CHANNELS), key=lambda z: z[:2]):
            sides = {int(roles[row]) for (_, _, row, ch) in it if roles[row] >= 0 and (family, digest, ch) not in blocked and (digest not in remove[ch])}
            violations += len(sides) > 1
    assert violations == 0
    original = pool.OUT / 'folds' / spec['fold']
    prompts = np.load(PROMPTS, allow_pickle=False)
    base = pool.load_base()
    scores = {}
    receipts = []
    for (j, ch) in enumerate(CHANNELS):
        previous = json.loads((out / 'PROGRESS.json').read_bytes()) if (out / 'PROGRESS.json').exists() else {}
        saved = next((v for v in previous.get('completed_channels', []) if v['channel'] == ch), None)
        if saved:
            assert sha(out / f'{ch}.vectors.npy') == saved['output_vectors_sha256']
            with (out / f'{ch}.vectors.npy').open('rb') as f:
                reused = np.load(f, allow_pickle=False)
            scores[ch] = contrastive(reused[ids], prompts)
            receipts.append(saved)
            del reused
            print(json.dumps(dict(channel=ch, resumed_verified_cache=True)), flush=True)
            continue
        t = time.perf_counter()
        vp = original / f'{ch}.vectors.npy'
        ip = original / f'{ch}.index.parquet'
        index = pd.read_parquet(ip).sort_values('numeric_row')
        assert np.array_equal(index.numeric_row, np.arange(8440))
        vectors = np.load(vp, allow_pickle=False).copy()
        original_available = index.availability.to_numpy(bool)
        vectors[roles < 0] = np.nan
        index.loc[roles < 0, 'availability'] = False
        if changed[ch]:
            records = pool.build_records(base, [ch])[ch]
            blocked_here = {digest for (family, digest, channel) in blocked if channel == ch}
            records = records.loc[records.numeric_row.isin(changed[ch]) & ~records.content_sha256.isin(blocked_here | remove[ch])].copy()
            legal = set(records.content_sha256)
            hierarchy = ('place_year_key',) if ch == 'google_text' else ('owner_day_hash', 'photo_id')
            records = records.sort_values(['numeric_row', *hierarchy, 'content_sha256'], kind='stable')
            adapter = pool.build_adapter(ch)
            try:

                @lru_cache(maxsize=4096)
                def read(k):
                    return adapter.read(k)
                (fresh, fv) = pool.streaming_nested_equal_pool(records, legal, read, hierarchy)
                rows = np.array(sorted(changed[ch]))
                vectors[rows] = fv[rows]
                for column in fresh.columns:
                    if column != 'numeric_row':
                        index.loc[rows, column] = fresh.loc[rows, column].to_numpy()
                read.cache_clear()
            finally:
                if hasattr(adapter, 'close'):
                    adapter.close()
            del records, fv, fresh
            gc.collect()
        assert np.isfinite(vectors[index.availability.to_numpy(bool)]).all()
        assert (np.isfinite(vectors).all(1) == index.availability.to_numpy(bool)).all()
        assert np.all(abs(np.linalg.norm(vectors[index.availability.to_numpy(bool)].astype(float), axis=1) - 1) < 1e-05)
        assert not np.any(index.availability.to_numpy(bool) & (legal_counts[:, j] == 0))
        index.to_parquet(out / f'{ch}.index.parquet', index=False)
        np.save(out / f'{ch}.vectors.npy', vectors, allow_pickle=False)
        scores[ch] = contrastive(vectors[ids], prompts)
        receipt = dict(channel=ch, changed_rows=len(changed[ch]), removed_content_groups=len(remove[ch]), actual_vector_rows=int(index.availability.sum()), original_vector_rows_in_design=int(original_available[ids].sum()), source_vectors_sha256=sha(vp), source_index_sha256=sha(ip), output_vectors_sha256=sha(out / f'{ch}.vectors.npy'), elapsed_seconds=time.perf_counter() - t, rss_gib=psutil.Process().memory_info().rss / 2 ** 30)
        receipts.append(receipt)
        write(out / 'PROGRESS.json', dict(status='running', case=args.case, completed_channels=receipts))
        print(json.dumps(receipt), flush=True)
        del vectors, index
        gc.collect()
    with np.load(OLD / 'interpretation/FIT_INPUT_LOCAL_ONLY' / f'{args.case}_fit.npz', allow_pickle=False) as a:
        years = a['xyz'][:, 2].astype(int)
        old_s = a['raw_s'].copy()
        old_o = a['raw_o'].copy()
    ranked = {}
    for (reference, by_year) in [('within_year_TRAIN', True), ('fixed_TRAIN', False)]:
        s = {ch: rank(v, years, n, by_year) for (ch, v) in scores.items()}
        f = average([s['flickr_author_text'], s['flickr_comment_text']])
        ranked[reference] = average([s['google_text'], f])
    arrays = dict(ids=ids, fit_n=np.array(n), years=years, old_s=old_s, old_o=old_o, **{f'raw_score_{k}': v for (k, v) in scores.items()}, **ranked)
    np.savez_compressed(out / 'SEMANTIC_MEASUREMENT.npz', **arrays)
    support = []
    for (reference, s) in [('old', old_s), *ranked.items()]:
        for (label, sl) in [('fit', slice(0, n)), ('held', slice(n, None)), ('both', slice(None))]:
            support.append(dict(reference=reference, role=label, n=len(s[sl]), any_S=int(np.isfinite(s[sl]).any(1).sum()), S_by_dimension=np.isfinite(s[sl]).sum(0).tolist(), paired_O_S_by_dimension=(np.isfinite(s[sl]) & np.isfinite(old_o[sl])).sum(0).tolist()))
    result = dict(status='complete', case=args.case, fold=spec['fold'], conflicting_legal_source_groups=len(conflicts), remaining_cross_side_source_groups=violations, channels=receipts, support=support, health_target_opened=False, neural_training_steps=0, original_outer_exclusions_preserved=True, calibration='Original prompt contrasts; percentile references fit on fitting side only. Fixed TRAIN reference is a new measurement candidate, not an adopted manuscript input.', video='Existing video not merged in this diagnostic; video provenance must be retained in a future complete input build.', elapsed_seconds=time.perf_counter() - start, script_sha256=sha(__file__), prompt_sha256=sha(PROMPTS), membership_sha256=sha(pool.MEMBERSHIP_DB), fold_exclusion_sha256=sha(pool.FOLD_DB))
    write(out / 'COMPLETE.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
