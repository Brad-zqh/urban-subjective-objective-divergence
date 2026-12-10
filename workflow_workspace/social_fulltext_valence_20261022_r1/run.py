"""Full-source social-text aspect screen, without keyword admission filters.

Reuses frozen NLI/ABSA code; machine candidates only, no final S/D or health fit.
Raw continuous spans, source roles and unverified locations remain explicit.
"""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import time
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), TMPDIR=_release_path('RUNTIME_ROOT', '.'), HF_HUB_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4')
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
ENGINE = BASE / 'subjective_ten_aspects_20261020_r1/run_measurement.py'
SOURCES = BASE / 'measurement_model_rebuild_20261019_r3/restricted/subjective_sources.sqlite'
DESCRIPTIONS = BASE / 'measurement_model_rebuild_20261019_r3/restricted/FLICKR_AUTHOR_DESCRIPTIONS_FIXED_2020.parquet'
COMMENTS = BASE / 'comment_multimodal_20261019_r1/restricted/COMMENT_CANDIDATES.parquet'

def module(name: str, path: Path):
    """Import checked local reusable code, not an unpinned remote module."""
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result
engine = module('frozen_social_engine', ENGINE)
engine.ROOT = ROOT
windowing = module('frozen_raw_windowing', BASE / 'google_longtext_20261022_r1/run.py')

def save(name: str, obj: dict) -> None:
    """Atomic E: status/checkpoint write."""
    p = ROOT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(8):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * 2 ** attempt)

def progress(stage: str, **kw) -> None:
    """Expose actual durable quantities, not a predicted completion rate."""
    import psutil
    save('progress.json', dict(stage=stage, pid=os.getpid(), create_time=psutil.Process().create_time(), updated=time.strftime('%Y-%m-%d %H:%M:%S'), formal=False, **kw))
engine.progress = progress
engine.save = save

def job_id(text_sha: str, facet: str, start: int, end: int, query: str) -> str:
    """Match old identity only for an exactly identical input and span."""
    return hashlib.sha256(f'{text_sha}:{facet}:{start}:{end}:{query.lower()}'.encode()).hexdigest()

def hypothesis(target: str) -> list[str]:
    """Use the exact existing NLI task, not a newly tuned sentiment prompt."""
    return [f'The writer evaluates {target}.', f'The writer expresses a favorable opinion about {target}.', f'The writer expresses an unfavorable opinion about {target}.']

def freeze_sources(con: sqlite3.Connection) -> dict:
    """Keep all nonempty source-period texts, including no-keyword records."""
    import pandas as pd
    manifest = ROOT / 'SOURCE_CONTRACT.json'
    if manifest.exists():
        m = json.loads(manifest.read_text('utf-8'))
        assert engine.digest(ENGINE) == m['engine_sha256'] and engine.digest(Path(__file__)) == m['driver_sha256']
        assert engine.digest(ROOT / 'restricted/SOURCE_REFERENCES.parquet') == m['references_sha256']
        return m
    descriptions = pd.read_parquet(DESCRIPTIONS).sort_values('photo_hash')
    old = sqlite3.connect(SOURCES.as_uri() + '?mode=ro', uri=True)
    try:
        expected = old.execute('SELECT count(*) FROM flickr_descriptions').fetchone()[0]
        assert len(descriptions) == expected == 39864
    finally:
        old.close()
    raw = pd.read_parquet(COMMENTS)
    eligible = raw[raw.publication_in_study_period & raw.nonempty_text].copy()
    assert eligible.measurement_tract.isna().all()
    a = pd.DataFrame(dict(record_id=descriptions.photo_hash, source='flickr_description', author_role='content_author', text_sha=descriptions.text_sha, author_hash=descriptions.author_hash, source_location_tract=descriptions.tract, publication_year=descriptions.year, source_capture_year=descriptions.capture_year, publication_date=descriptions.upload_date, source_updated_date=descriptions.last_update_date, source_coordinate_conflict=False, historical_wording_verified=descriptions.historical_wording_verified.astype(bool)))
    b = pd.DataFrame(dict(record_id=eligible.record_hash, source=eligible.source, author_role=eligible.author_role, text_sha=eligible.text_sha256, author_hash=eligible.author_hash, source_location_tract=eligible.source_location_tract, publication_year=eligible.comment_year, source_capture_year=None, publication_date=eligible.comment_published_at, source_updated_date=eligible.comment_updated_at, source_coordinate_conflict=eligible.source_coordinate_conflict, historical_wording_verified=eligible.historical_wording_verified))
    refs = pd.concat([a, b], ignore_index=True)
    assert len(refs) == len(descriptions) + len(eligible) == 95812
    assert not refs.duplicated(['source', 'record_id']).any()
    refs['measurement_tract'] = None
    refs['environment_object_verified'] = False
    refs['qualified_S'] = False
    refs.to_parquet(ROOT / 'restricted/SOURCE_REFERENCES.parquet', index=False)
    texts = pd.concat([descriptions[['text_sha', 'text']], eligible[['text_sha256', 'text']].rename(columns={'text_sha256': 'text_sha'})])
    texts = texts.drop_duplicates().sort_values('text_sha')
    assert texts.text_sha.is_unique and set(refs.text_sha) == set(texts.text_sha)
    con.execute('CREATE TABLE IF NOT EXISTS input_texts(text_sha TEXT PRIMARY KEY,text TEXT NOT NULL,prepared INTEGER DEFAULT 0)')
    for (sha, text) in texts.itertuples(index=False):
        assert hashlib.sha256(text.encode('utf-8')).hexdigest() == sha
        con.execute('INSERT OR IGNORE INTO input_texts(text_sha,text) VALUES (?,?)', (sha, text))
        assert con.execute('SELECT text FROM input_texts WHERE text_sha=?', (sha,)).fetchone()[0] == text
    con.commit()
    m = dict(driver_sha256=engine.digest(Path(__file__)), engine_sha256=engine.digest(ENGINE), core_sha256=engine.digest(engine.CORE), window_code_sha256=engine.digest(Path(windowing.__file__)), source_database_sha256=engine.digest(SOURCES), comment_source_sha256=engine.digest(COMMENTS), description_source_sha256=engine.digest(DESCRIPTIONS), description_records=len(descriptions), references_sha256=engine.digest(ROOT / 'restricted/SOURCE_REFERENCES.parquet'), source_records=len(refs), distinct_texts=len(texts), raw_comment_rows=len(raw), eligible_comment_rows=len(eligible), roles=refs.groupby(['source', 'author_role']).size().reset_index(name='records').to_dict('records'), aspects={s[0]: s[2] for s in engine.SPECS}, no_keyword_admission_gate=True, source_scope='all existing period/nonempty Flickr descriptions, Flickr comments, YouTube comments', image_inference=False, video_route_attribution=False, health_training=False, formal=False, batch=engine.BATCH, seed=engine.SEED, dtype='float32', max_tokens=512, scope_min=engine.THRESHOLD, polarity_min=engine.THRESHOLD, margin=engine.MARGIN, nli_files_sha256={p.name: engine.digest(p) for p in engine.NLI.iterdir() if p.is_file()}, absa_files_sha256={p.name: engine.digest(p) for p in engine.ABSA.iterdir() if p.is_file()})
    save(manifest.name, m)
    return m

def prepare(con: sqlite3.Connection, contract: dict) -> None:
    """One continuous token-bounded partition per text, then all ten aspects."""
    from transformers import AutoTokenizer
    if (ROOT / 'INPUT_MANIFEST.json').exists():
        return
    tok = AutoTokenizer.from_pretrained(engine.NLI, local_files_only=True, use_fast=False)
    hypotheses = [h for s in engine.SPECS for h in hypothesis(s[2])]
    longest = max(hypotheses, key=lambda h: len(tok(h, add_special_tokens=False)['input_ids']))
    con.execute('CREATE TABLE IF NOT EXISTS window_accounting(text_sha TEXT PRIMARY KEY,windows INTEGER NOT NULL,characters INTEGER NOT NULL)')
    total = contract['distinct_texts']
    done = con.execute('SELECT count(*) FROM input_texts WHERE prepared=1').fetchone()[0]
    for (sha, text) in con.execute('SELECT text_sha,text FROM input_texts WHERE prepared=0 ORDER BY text_sha').fetchall():
        spans = windowing.spans(text, lambda s: len(tok(s, longest, truncation=False)['input_ids']) <= 512)
        for (start, end) in spans:
            evidence = text[start:end]
            for (facet, _, target, pattern, *_) in engine.SPECS:
                match = re.search('\\b(?:' + pattern + ')\\b', evidence, re.I)
                query = match.group() if match else target
                jid = job_id(sha, facet, start, end, query)
                con.execute('INSERT OR IGNORE INTO jobs(job_id,text_sha,facet,start,end,evidence,aspect_term) VALUES (?,?,?,?,?,?,?)', (jid, sha, facet, start, end, evidence, query))
        con.execute('INSERT OR REPLACE INTO window_accounting VALUES (?,?,?)', (sha, len(spans), len(text)))
        con.execute('UPDATE input_texts SET prepared=1 WHERE text_sha=?', (sha,))
        con.commit()
        done += 1
        if done % 256 == 0:
            progress('preparing_all_source_texts', prepared_texts=done, total_texts=total)
    del tok
    gc.collect()
    fields = ['scope', 'positive', 'negative', 'nli_label', 'truncated', 'absa_positive', 'absa_negative', 'absa_neutral', 'candidate_label']
    reuse = []
    for name in ['subjective_ten_aspects_20261020_r1', 'comment_ten_aspects_20261021_r1']:
        old = BASE / name
        ex = json.loads((old / 'EXECUTION.json').read_text('utf-8'))
        assert ex.get('script_sha256', ex.get('engine_sha256')) == engine.digest(ENGINE)
        con.execute('ATTACH DATABASE ? AS previous', ((old / 'restricted/measurement.sqlite').as_uri() + '?mode=ro',))
        before = con.execute('SELECT count(*) FROM jobs WHERE nli_label IS NOT NULL').fetchone()[0]
        for field in fields:
            con.execute(f'UPDATE jobs SET {field}=(SELECT p.{field} FROM previous.jobs p\n                WHERE p.job_id=jobs.job_id AND p.text_sha=jobs.text_sha AND p.facet=jobs.facet\n                AND p.start=jobs.start AND p.end=jobs.end AND p.evidence=jobs.evidence AND p.aspect_term=jobs.aspect_term)\n                WHERE job_id IN (SELECT job_id FROM previous.jobs) AND {field} IS NULL')
        con.commit()
        after = con.execute('SELECT count(*) FROM jobs WHERE nli_label IS NOT NULL').fetchone()[0]
        con.execute('DETACH DATABASE previous')
        reuse.append(dict(parent=name, conditions=after - before))
    con.execute('CREATE INDEX IF NOT EXISTS jobs_nli_state_job ON jobs(nli_label,job_id)')
    con.execute('CREATE INDEX IF NOT EXISTS jobs_absa_state_job ON jobs(candidate_label,job_id)')
    con.commit()
    count = con.execute('SELECT count(*) FROM jobs').fetchone()[0]
    windows = con.execute('SELECT sum(windows) FROM window_accounting').fetchone()[0]
    assert count == 10 * windows
    save('INPUT_MANIFEST.json', dict(source_records=contract['source_records'], distinct_texts=total, raw_windows=windows, conditions=count, reuse=reuse, no_keyword_gate=True, lexical_match_selects_query_only=True, implicit_query_not_validated_explicit_absa=True, overlapping_windows=False, all_raw_characters_retained=True, measurement_tracts_assigned=0, final_S_or_D=False, health_training=False, formal=False))

def probe(con: sqlite3.Connection) -> None:
    """Real-source CUDA reproducibility check before continuing the complete queue."""
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    engine.wait_resource('reproducibility_probe')
    rows = con.execute('SELECT facet,evidence FROM jobs ORDER BY job_id LIMIT 8').fetchall()
    definitions = {s[0]: s[2] for s in engine.SPECS}
    tok = AutoTokenizer.from_pretrained(engine.NLI, local_files_only=True, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(engine.NLI, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32).eval().to('cuda')
    texts = [text for (f, text) in rows for _ in range(3)]
    queries = [h for (f, text) in rows for h in hypothesis(definitions[f])]
    inp = tok(texts, queries, truncation=False, padding=True, return_tensors='pt').to('cuda')
    assert inp.input_ids.shape[1] <= 512
    with torch.inference_mode():
        first = model(**inp).logits.float().cpu().numpy()
        second = model(**inp).logits.float().cpu().numpy()
    assert np.array_equal(first, second)
    save('REPRODUCIBILITY_PROBE.json', dict(real_source_pairs=len(texts), same_batch_logits_exact=True, device='cuda', not_local_validity=True, formal=False))
    del model, tok, inp
    gc.collect()
    torch.cuda.empty_cache()

def aggregate(con: sqlite3.Connection) -> None:
    """Deduplicate windows at text/aspect, but preserve positive-negative conflict."""
    import pandas as pd
    refs = pd.read_parquet(ROOT / 'restricted/SOURCE_REFERENCES.parquet')
    query = "SELECT text_sha,facet,MAX(candidate_label='positive') positive,\n        MAX(candidate_label='negative') negative FROM jobs\n        WHERE candidate_label IN ('positive','negative') GROUP BY text_sha,facet"
    units = pd.read_sql_query(query, con)
    units['mixed'] = units.positive.astype(bool) & units.negative.astype(bool)
    result = refs.merge(units, on='text_sha', validate='many_to_many')
    assert result.measurement_tract.isna().all() and (not result.duplicated(['source', 'record_id', 'facet']).any())
    result.to_parquet(ROOT / 'restricted/RECORD_ASPECT_CANDIDATES.parquet', index=False)
    summary = result.groupby(['source', 'author_role', 'facet'], as_index=False).agg(candidate_source_records=('record_id', 'nunique'), positive=('positive', 'sum'), negative=('negative', 'sum'), mixed=('mixed', 'sum'))
    summary.to_csv(ROOT / 'CANDIDATES_BY_ROLE.csv', index=False)
    manifest = json.loads((ROOT / 'INPUT_MANIFEST.json').read_text('utf-8'))
    save('COMPLETION.json', dict(conditions=manifest['conditions'], source_records=len(refs), candidate_record_aspects=len(result), candidate_source_records=len(result[['source', 'record_id']].drop_duplicates()), nli_labels=dict(con.execute('SELECT nli_label,count(*) FROM jobs GROUP BY nli_label')), candidate_labels=dict(con.execute('SELECT candidate_label,count(*) FROM jobs GROUP BY candidate_label')), locations_assigned=0, qualified_S_coverage=False, final_S_or_D=False, health_training=False, engineering_audit_pending=True, formal=False))
    progress('full_social_text_screening_complete_audit_pending', conditions=manifest['conditions'])

def main() -> None:
    """One source-complete CUDA worker, no health training or external mutation."""
    import psutil
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    (ROOT / 'restricted').mkdir(parents=True, exist_ok=True)
    profile = module('deterministic_social', BASE / 'reproducibility_20261020_r1/deterministic_inference.py')
    settings = profile.configure_local_inference(engine.SEED)
    torch.set_num_threads(4)
    assert torch.cuda.is_available(), 'CUDA required, no CPU neural fallback'
    fd = os.open(ROOT / 'run.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(dict(pid=os.getpid(), create_time=psutil.Process().create_time(), command=psutil.Process().cmdline())).encode())
    con = None
    try:
        progress('freezing_full_social_sources')
        con = engine.connect()
        contract = freeze_sources(con)
        for (name, root) in [('nli', engine.NLI), ('absa', engine.ABSA)]:
            assert all((engine.digest(root / p) == h for (p, h) in contract[name + '_files_sha256'].items()))
        prepare(con, contract)
        if args.prepare_only:
            progress('prepared_not_inferred')
            return
        save('EXECUTION.json', dict(settings=settings, pid=os.getpid(), device='cuda', batch=engine.BATCH, torch=torch.__version__, engine_sha256=engine.digest(ENGINE), neural_cpu_fallback=False, health_training=False))
        if not (ROOT / 'REPRODUCIBILITY_PROBE.json').exists():
            probe(con)
        engine.classify(con, 'nli')
        engine.classify(con, 'absa')
        con.execute("UPDATE jobs SET candidate_label='unresolved' WHERE candidate_label IS NULL AND nli_label='unresolved'")
        con.commit()
        aggregate(con)
    except Exception as e:
        save('failure.json', dict(error=repr(e), updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        raise
    finally:
        if con is not None:
            con.close()
        os.close(fd)
        (ROOT / 'run.lock').unlink(missing_ok=True)
if __name__ == '__main__':
    main()
