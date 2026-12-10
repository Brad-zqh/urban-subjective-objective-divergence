"""Recover skipped Google long texts with traceable, bounded raw-text windows.

These are window-level candidate labels, not document sentiment or final S/D.
No source, model, completed prediction or health outcome is changed.
"""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from collections import Counter
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), TMPDIR=_release_path('RUNTIME_ROOT', '.'), HF_HUB_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4')
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
MAIN = BASE / 'google_fulltext_20261021_r1'
SUPP = BASE / 'google_rating_supplement_20261021_r1'
MODEL = BASE / 'urban_sentiment_benchmark_20261019_r1/domain_adaptation/best_checkpoint'
SOURCE = BASE / 'measurement_model_rebuild_20261019_r3/restricted/subjective_sources.sqlite'
ASPECTS = {'crime_safety': 'safety from crime or personal threats', 'quietness': 'quietness versus noise', 'vegetation': 'green spaces and nature'}
CLASSES = ['none', 'positive', 'negative', 'conflict']
SHARD = 512

def sha(path: Path) -> str:
    """Hash a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda : f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def save(name: str, obj: Any) -> None:
    """Commit JSON atomically on E:."""
    p = ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for i in range(8):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if i == 7:
                raise
            time.sleep(0.05 * 2 ** i)

def progress(stage: str, **kw: Any) -> None:
    """Publish committed work, never guessed GPU occupancy."""
    import psutil
    obj = dict(stage=stage, pid=os.getpid(), create_time=psutil.Process().create_time(), updated=time.strftime('%Y-%m-%d %H:%M:%S'), formal=False, **kw)
    save('progress.json', obj)
    print(json.dumps(obj), flush=True)

def spans(text: str, fits: Callable[[str], bool]) -> list[tuple[int, int]]:
    """Recursively partition raw characters; prefer sentence/whitespace boundaries.

    Retains every character, does not decode/rewrite tokens, has no overlap and
    does not turn separate positive/negative windows into an averaged valence.
    """
    result = []
    pending = [(0, len(text))]
    while pending:
        (a, b) = pending.pop()
        if fits(text[a:b]):
            result.append((a, b))
            continue
        if b - a <= 1:
            raise ValueError('Query/context cannot fit even one raw character')
        mid = (a + b) // 2
        lo = a + (b - a) // 4
        hi = b - (b - a) // 4
        boundaries = [a + m.end() for m in re.finditer('[.!?。！？]\\s+|\\n+', text[a:b]) if lo < a + m.end() < hi]
        if not boundaries:
            boundaries = [a + m.end() for m in re.finditer('\\s+', text[a:b]) if lo < a + m.end() < hi]
        cut = min(boundaries, key=lambda x: abs(x - mid)) if boundaries else mid
        pending.extend([(cut, b), (a, cut)])
    assert result[0][0] == 0 and result[-1][1] == len(text)
    assert all((result[i][1] == result[i + 1][0] for i in range(len(result) - 1)))
    return result

def connections(root: Path) -> sqlite3.Connection:
    """Read source/queue without mutating frozen parent databases."""
    source = SOURCE if root == MAIN else SUPP / 'restricted/source.sqlite'
    con = sqlite3.connect((root / 'restricted/queue.sqlite').as_uri() + '?mode=ro', uri=True)
    con.execute('ATTACH DATABASE ? AS src', (source.as_uri() + '?mode=ro',))
    return con

def audit_supplement() -> None:
    """Check all three supplementary shards and original source counts."""
    import numpy as np
    import pandas as pd
    contract = json.loads((SUPP / 'CONTRACT.json').read_text('utf-8'))
    assert sha(SUPP / 'run_supplement.py') == contract['wrapper_sha256']
    assert sha(MAIN / 'run_fulltext.py') == contract['code_sha256']
    assert sha(SUPP / 'restricted/source.sqlite') == contract['source_sha256']
    assert sha(SUPP / 'restricted/SOURCE_REFERENCES.parquet') == contract['refs_sha256']
    con = connections(SUPP)
    units = 0
    sources = 0
    labels = Counter()
    try:
        for p in sorted((SUPP / 'shards').glob('*.parquet')):
            meta = json.loads(p.with_suffix('.json').read_text('utf-8'))
            assert sha(p) == meta['data_sha256'] and meta['contract_sha256'] == sha(SUPP / 'CONTRACT.json')
            d = pd.read_parquet(p)
            u = pd.read_sql_query('SELECT seq,place_hash,text_sha,source_records FROM units WHERE seq BETWEEN ? AND ? ORDER BY seq', con, params=(meta['first_seq'], meta['last_seq']))
            assert len(d) == len(u) * 3 == meta['conditions']
            assert d.facet.tolist() == list(ASPECTS) * len(u)
            for c in ['seq', 'place_hash', 'text_sha', 'source_records']:
                assert d[c].tolist() == [x for x in u[c] for _ in ASPECTS]
            valid = d.label.isin(CLASSES)
            v = d.loc[valid, ['logit_' + c for c in CLASSES]].to_numpy()
            assert np.isfinite(v).all() and d.loc[valid, 'label'].tolist() == [CLASSES[i] for i in v.argmax(1)]
            assert d.loc[valid, 'token_length'].le(512).all()
            assert d.loc[d.label.eq('unresolved_overlong'), 'token_length'].gt(512).all()
            assert set(d.label).issubset(set(CLASSES) | {'unresolved_overlong'})
            units += len(u)
            sources += int(u.source_records.sum())
            labels.update(d.label)
        assert units == contract['units'] and sources == contract['source_records']
        assert con.execute('SELECT count(*) FROM src.google_reviews WHERE eligible=1').fetchone()[0] == sources
    finally:
        con.close()
    save('SUPPLEMENT_ALL_RECORD_AUDIT.json', dict(units=units, source_records=sources, conditions=units * 3, labels=dict(labels), all_shards_checked=True, source_contract_sha256=sha(SUPP / 'CONTRACT.json'), not_local_validity=True, formal=False))

def prepare(tokenizer: Any) -> dict:
    """Prepare every previously unresolved condition with cached exact pair tokens."""
    import pandas as pd
    if (ROOT / 'CONTRACT.json').exists():
        c = json.loads((ROOT / 'CONTRACT.json').read_text('utf-8'))
        assert c['code_sha256'] == sha(Path(__file__))
        return c
    audit_supplement()
    parts = []
    parent_hashes = {}
    manifest = []
    for origin in [MAIN, SUPP]:
        assert (origin / 'COMPLETION.json').exists() and (not (origin / 'run.lock').exists())
        parent_hashes[origin.name] = sha(origin / 'CONTRACT.json')
        expected = json.loads((origin / 'COMPLETION.json').read_text('utf-8'))['overlong_unresolved']
        picked = []
        for (i, p) in enumerate(sorted((origin / 'shards').glob('*.parquet'))):
            meta = json.loads(p.with_suffix('.json').read_text('utf-8'))
            if meta['overlong']:
                assert sha(p) == meta['data_sha256']
                d = pd.read_parquet(p, columns=['seq', 'place_hash', 'text_sha', 'facet', 'token_length', 'label'])
                d = d[d.label.eq('unresolved_overlong')].copy()
                d['origin'] = origin.name
                picked.append(d)
                manifest.append(dict(path=str(p), sha256=meta['data_sha256']))
            if i % 300 == 0:
                progress('collecting_skipped_longtext_conditions', origin=origin.name, shards_scanned=i + 1)
        d = pd.concat(picked, ignore_index=True)
        assert len(d) == expected
        parts.append(d)
    cases = pd.concat(parts, ignore_index=True).sort_values(['origin', 'seq', 'facet']).reset_index(drop=True)
    assert len(cases) == 14800 and (not cases.duplicated(['origin', 'seq', 'facet']).any())
    cases.to_parquet(ROOT / 'restricted/CASES.parquet', index=False)
    conns = {p.name: connections(p) for p in [MAIN, SUPP]}
    buffer = []
    shards = []
    wid = 0

    def flush() -> None:
        nonlocal buffer
        p = ROOT / f'inputs/input_{len(shards):05d}.parquet'
        pd.DataFrame(buffer).to_parquet(p, index=False)
        shards.append(dict(path=str(p), sha256=sha(p), windows=len(buffer)))
        buffer = []
    try:
        for (i, r) in enumerate(cases.itertuples(index=False)):
            (text, title) = conns[r.origin].execute('SELECT c.text,p.title FROM units u\n                JOIN src.contents c USING(text_sha) JOIN places p USING(place_hash) WHERE u.seq=?', (int(r.seq),)).fetchone()
            assert hashlib.sha256(text.encode('utf-8')).hexdigest() == r.text_sha
            q = 'TARGET LOCATION: ' + title + '; ASPECT: ' + ASPECTS[r.facet]
            encode = lambda s: tokenizer(s, q, truncation=False)['input_ids']
            assert len(encode(text)) == r.token_length > 512
            for (a, b) in spans(text, lambda s: len(encode(s)) <= 512):
                ids = encode(text[a:b])
                assert 0 < len(ids) <= 512
                buffer.append(dict(window_id=wid, case_id=i, origin=r.origin, seq=int(r.seq), place_hash=r.place_hash, text_sha=r.text_sha, facet=r.facet, start=a, end=b, window_text_sha256=hashlib.sha256(text[a:b].encode('utf-8')).hexdigest(), token_length=len(ids), input_ids=ids))
                wid += 1
                if len(buffer) == SHARD:
                    flush()
            if i % 100 == 0:
                progress('pretokenizing_raw_text_windows', done_conditions=i + 1, total_conditions=len(cases), prepared_windows=wid)
    finally:
        for c in conns.values():
            c.close()
    if buffer:
        flush()
    c = dict(code_sha256=sha(Path(__file__)), parent_contracts_sha256=parent_hashes, model_files_sha256=json.loads((MAIN / 'CONTRACT.json').read_text('utf-8'))['model_files_sha256'], cases_sha256=sha(ROOT / 'restricted/CASES.parquet'), conditions=len(cases), windows=wid, input_shards=shards, source_shards=manifest, split_rule='recursive contiguous raw-character spans; sentence/whitespace preferred', overlapping_windows=False, document_sentiment_aggregation=False, unchanged_parent_predictions=True, classes=CLASSES, aspects=ASPECTS, max_tokens=512, seed=20261022, dtype='float32', final_S_or_D=False, formal=False)
    save('CONTRACT.json', c)
    return c

def infer(contract: dict, tokenizer: Any) -> None:
    """Benchmark fixed inputs, then prefetch pretokenized shards into CUDA only."""
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForSequenceClassification
    assert torch.cuda.is_available()
    torch.manual_seed(20261022)
    torch.cuda.manual_seed_all(20261022)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32).eval().to('cuda')
    assert all((p.device.type == 'cuda' for p in model.parameters()))

    def forward(ids: list) -> np.ndarray:
        encoded = tokenizer.pad([{'input_ids': list(map(int, x)), 'attention_mask': [1] * len(x)} for x in ids], padding=True, return_tensors='pt')
        batch = {k: v.pin_memory().to('cuda', non_blocking=True) for (k, v) in encoded.items()}
        with torch.inference_mode():
            return model(**batch).logits.float().cpu().numpy()
    sample = pd.read_parquet(contract['input_shards'][0]['path']).iloc[:128]
    fixed = sample.input_ids.tolist()
    results = []
    baseline = None
    baseline_time = None
    progress('benchmarking_cuda_batch16_32_64', benchmark_windows=len(fixed))
    forward(fixed[:8])
    for batch in [16, 32, 64]:
        torch.cuda.empty_cache()
        (free, _) = torch.cuda.mem_get_info()
        if free < 2 * 2 ** 30:
            break
        try:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = np.concatenate([forward(fixed[i:i + batch]) for i in range(0, len(fixed), batch)])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if baseline is None:
                baseline = pred
                baseline_time = elapsed
            exact_labels = bool(np.array_equal(baseline.argmax(1), pred.argmax(1)))
            delta = float(np.max(np.abs(pred - baseline)))
            results.append(dict(batch=batch, seconds=elapsed, windows_per_second=len(fixed) / elapsed, speedup=baseline_time / elapsed, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20, labels_equal=exact_labels, max_abs_logit_delta=delta, accepted=exact_labels and delta <= 0.0001))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            results.append(dict(batch=batch, accepted=False, reason='CUDA OOM; no CPU fallback'))
            break
    accepted = [r for r in results if r['accepted']]
    if not accepted:
        raise RuntimeError('No validated CUDA batch configuration')
    selected = max(accepted, key=lambda r: r['windows_per_second'])['batch']
    save('BATCH_BENCHMARK.json', dict(results=results, selected_batch=selected, sample_input_sha256=contract['input_shards'][0]['sha256'], not_local_accuracy=True, formal=False))
    replay_a = forward(fixed[:selected])
    replay_b = forward(fixed[:selected])
    assert np.array_equal(replay_a, replay_b)
    save('REPRODUCIBILITY_PROBE.json', dict(same_batch_logits_exact=True, batch=selected, torch=torch.__version__, transformers=__import__('transformers').__version__, formal=False))
    done = 0
    counts = Counter()
    contract_sha = sha(ROOT / 'CONTRACT.json')

    def load(item: dict) -> Any:
        p = Path(item['path'])
        assert sha(p) == item['sha256']
        return pd.read_parquet(p)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(load, contract['input_shards'][0])
        for (i, item) in enumerate(contract['input_shards']):
            d = pending.result()
            if i + 1 < len(contract['input_shards']):
                pending = pool.submit(load, contract['input_shards'][i + 1])
            outpath = ROOT / f'outputs/output_{i:05d}.parquet'
            metapath = outpath.with_suffix('.json')
            if metapath.exists():
                m = json.loads(metapath.read_text('utf-8'))
                assert m['contract_sha256'] == contract_sha and sha(outpath) == m['data_sha256']
                old = pd.read_parquet(outpath, columns=['label'])
                counts.update(old.label)
                done += len(old)
                continue
            ids = d.input_ids.tolist()
            pred = np.concatenate([forward(ids[j:j + selected]) for j in range(0, len(ids), selected)])
            assert np.isfinite(pred).all()
            out = d.drop(columns='input_ids')
            out['label'] = [CLASSES[j] for j in pred.argmax(1)]
            for (k, c) in enumerate(CLASSES):
                out['logit_' + c] = pred[:, k]
            temp = outpath.with_suffix('.uncommitted.parquet')
            out.to_parquet(temp, index=False)
            temp.replace(outpath)
            save(str(metapath.relative_to(ROOT)), dict(data_sha256=sha(outpath), contract_sha256=contract_sha, input_sha256=item['sha256'], windows=len(out), batch=selected))
            done += len(out)
            counts.update(out.label)
            progress('cuda_window_inference', done_windows=done, total_windows=contract['windows'], batch=selected, committed_shards=i + 1, total_shards=len(contract['input_shards']))
    assert done == contract['windows']
    save('COMPLETION.json', dict(windows=done, conditions=contract['conditions'], labels=dict(counts), window_level_only=True, document_sentiment_aggregation=False, not_local_validity=True, formal=False))
    progress('complete_window_inference', done_windows=done, total_windows=done, batch=selected)

def main(prepare_only: bool=False) -> None:
    """Protect inputs, make a resumable queue, use no neural CPU fallback."""
    import psutil
    from transformers import AutoTokenizer
    for p in ['restricted', 'inputs', 'outputs']:
        (ROOT / p).mkdir(parents=True, exist_ok=True)
    fd = os.open(ROOT / 'run.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(dict(pid=os.getpid(), create_time=psutil.Process().create_time(), command=psutil.Process().cmdline())).encode())
    try:
        progress('checking_frozen_models_and_parents')
        c = json.loads((MAIN / 'CONTRACT.json').read_text('utf-8'))
        for (p, h) in c['model_files_sha256'].items():
            assert sha(MODEL / p) == h
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=False)
        contract = prepare(tokenizer)
        if not prepare_only:
            infer(contract, tokenizer)
    except Exception as e:
        save('failure.json', dict(error=repr(e), updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        raise
    finally:
        os.close(fd)
        (ROOT / 'run.lock').unlink(missing_ok=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    main(a.prepare_only)
