"""Frozen ten-aspect text screening; machine candidates, not a validated scale.

Python 3.10+. Exact source sentences remain restricted. No health training.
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
import logging
import os
from pathlib import Path
import re
import sqlite3
import time
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
SOURCE = BASE / 'measurement_model_rebuild_20261019_r3'
ABSA = Path(_release_path('ASSET_CACHE', 'user-cache/huggingface/hub/models--yangheng--deberta-v3-base-absa-v1.1/snapshots/10c9dff335a44073e1352360c3a7bc54dc58eb01'))
NLI = BASE / 'valence_trial_20261018_r1/models/nli'
CORE = BASE / 'core_attribute_valence_20261019_r1/run_core.py'
SEED = 20261020
THRESHOLD = 0.7
MARGIN = 0.2
BATCH = 32
COMMIT_CONDITIONS = 256
MAX_LENGTH = 512
LOG = logging.getLogger(__name__)

def load_specs() -> tuple[list, object]:
    """Reuse the already documented ten definitions and attribute guards."""
    spec = importlib.util.spec_from_file_location('frozen_core_definitions', CORE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (module.SPECS, module.attribute_guard)
(SPECS, ATTRIBUTE_GUARD) = load_specs()

def save(name: str, value: dict) -> None:
    """Atomically write current status, never overwrite a committed data shard."""
    target = ROOT / name
    tmp = target.with_suffix(target.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(target)

def digest(path: Path) -> str:
    """Hash a source in bounded memory."""
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda : stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def progress(stage: str, **values: object) -> None:
    """Expose actual committed quantities and heartbeat time to PowerShell."""
    save('progress.json', {'stage': stage, 'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid(), 'formal': False, **values})

def connect() -> sqlite3.Connection:
    """Keep exact text and model output in a restricted local database."""
    (ROOT / 'restricted').mkdir(exist_ok=True)
    con = sqlite3.connect(ROOT / 'restricted/measurement.sqlite', timeout=60)
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('CREATE TABLE IF NOT EXISTS jobs(\n        job_id TEXT PRIMARY KEY,text_sha TEXT NOT NULL,facet TEXT NOT NULL,\n        start INTEGER NOT NULL,end INTEGER NOT NULL,evidence TEXT NOT NULL,aspect_term TEXT NOT NULL,\n        scope REAL,positive REAL,negative REAL,nli_label TEXT,truncated INTEGER,\n        absa_positive REAL,absa_negative REAL,absa_neutral REAL,candidate_label TEXT)')
    con.execute('CREATE INDEX IF NOT EXISTS jobs_pending_nli ON jobs(job_id) WHERE nli_label IS NULL')
    con.execute("CREATE INDEX IF NOT EXISTS jobs_pending_absa ON jobs(job_id) WHERE nli_label IN ('positive','negative') AND candidate_label IS NULL")
    con.execute('CREATE INDEX IF NOT EXISTS jobs_nli_done ON jobs(nli_label)')
    con.execute('CREATE INDEX IF NOT EXISTS jobs_absa_done ON jobs(candidate_label)')
    return con

def windows(text: str, pattern: str) -> list[tuple[int, int, str]]:
    """Return exact target sentences with at most one adjacent context sentence.

    O(sentences + matches); no hand-written outdoor anchor gate. A target must
    occur in the centre sentence. Adjacent context alone cannot create a target.
    """
    spans = [(m.start(), m.end()) for m in re.finditer('[^.!?\\r\\n]+(?:[.!?]+|(?=[\\r\\n])|$)', text)]
    compiled = re.compile('\\b(?:' + pattern + ')\\b', re.I)
    result = []
    for (i, (start, end)) in enumerate(spans):
        match = compiled.search(text, start, end)
        if match:
            (left, right) = (spans[max(0, i - 1)][0], spans[min(len(spans) - 1, i + 1)][1])
            result.append((left, right, match.group()))
    return sorted(set(result))

def prepare(con: sqlite3.Connection) -> None:
    """Scan all cached topic texts, retaining spans and immutable source hashes."""
    if (ROOT / 'INPUT_MANIFEST.json').exists():
        return
    source_db = SOURCE / 'restricted/subjective_sources.sqlite'
    raw = sqlite3.connect('file:' + source_db.as_posix() + '?mode=ro', uri=True)
    total = raw.execute('SELECT COUNT(*) FROM contents WHERE facet_bits != 0').fetchone()[0]
    count = 0
    for (sha, text, bits) in raw.execute('SELECT text_sha,text,facet_bits FROM contents WHERE facet_bits != 0 ORDER BY text_sha'):
        for (facet, _, target, pattern, *_) in SPECS:
            for (start, end, term) in windows(text, pattern):
                evidence = text[start:end]
                if not ATTRIBUTE_GUARD(facet, evidence):
                    continue
                identity = hashlib.sha256(f'{sha}:{facet}:{start}:{end}:{term.lower()}'.encode()).hexdigest()
                con.execute('INSERT OR IGNORE INTO jobs(job_id,text_sha,facet,start,end,evidence,aspect_term) VALUES (?,?,?,?,?,?,?)', (identity, sha, facet, start, end, evidence, term))
        count += 1
        if count % 2000 == 0:
            con.commit()
            progress('preparing_exact_sentence_windows', scanned_texts=count, total_texts=total, committed_conditions=con.execute('SELECT COUNT(*) FROM jobs').fetchone()[0])
    con.commit()
    raw.close()
    counts = dict(con.execute('SELECT facet,COUNT(*) FROM jobs GROUP BY facet'))
    save('INPUT_MANIFEST.json', {'topic_texts_scanned': count, 'conditions': sum(counts.values()), 'per_aspect_conditions': counts, 'source_database_sha256': digest(source_db), 'core_definition_sha256': digest(CORE), 'worker_sha256': digest(Path(__file__)), 'absa_revision': ABSA.name, 'nli_revision': 'fa2804872c3b4bd748f38c0185cc85775361e735', 'settings': {'seed': SEED, 'batch': BATCH, 'max_length': MAX_LENGTH, 'scope_min': THRESHOLD, 'polarity_min': THRESHOLD, 'polarity_margin': MARGIN}, 'no_manual_outdoor_anchor': True, 'unmentioned_is_missing': True, 'probabilities_calibrated': False, 'final_S_or_D': False, 'health_training': False})

def objectives() -> None:
    """Reuse fixed-frame GSV physical measurements, keeping every time-proxy flag."""
    import pandas as pd
    path = BASE / 'gsv_2020_temporal_proxy_20261019_r1/STRUCTURAL_PIXELS_WITH_2020_PROXY.parquet'
    d = pd.read_parquet(path)
    assert len(d) == 9612 and (not d.duplicated(['tract', 'year']).any())
    d.to_parquet(ROOT / 'OBJECTIVE_GSV_PHYSICAL_WITH_MASKS.parquet', index=False)
    rows = []
    for (year, group) in d.groupby('year'):
        assert len(group) == 801
        for field in ['green', 'sky', 'walk_surface', 'vehicle']:
            observed = group[field].notna() & group.direct_observed.fillna(False)
            proxy = group[field].notna() & group.has_temporal_proxy.fillna(False)
            rows.append({'year': int(year), 'physical_field': field, 'tract_denominator': 801, 'direct_observed': int(observed.sum()), 'temporal_proxy_only': int(proxy.sum()), 'missing': int(group[field].isna().sum()), 'favourability_validated': False, 'paired_OS_qualified': False})
    pd.DataFrame(rows).to_csv(ROOT / 'OBJECTIVE_GSV_YEAR_COVERAGE.csv', index=False)
    save('OBJECTIVE_REUSE_MANIFEST.json', {'source': str(path), 'sha256': digest(path), 'rows': len(d), 'geography': 'fixed_2020_city_support_801', 'green': 'visible vegetation pixel share, not NDVI or author attitude', 'sky': 'physical openness only, no universal favourable direction', 'walk_surface': 'visible surface, not route connectivity', 'vehicle': 'visible instantaneous vehicles, not AADT; 2020 remains missing', 'final_S_or_D': False, 'neural_reencoding': False})

def label(scope: float, positive: float, negative: float, truncated: bool) -> str:
    """Apply frozen candidate screening, not a calibrated sentiment intensity."""
    if truncated or scope < THRESHOLD:
        return 'unresolved'
    if positive >= THRESHOLD and positive - negative >= MARGIN:
        return 'positive'
    if negative >= THRESHOLD and negative - positive >= MARGIN:
        return 'negative'
    return 'unresolved'

def wait_resource(stage: str) -> None:
    """Never stop competing projects or fall back to CPU neural inference."""
    import torch
    import psutil
    assert torch.cuda.is_available(), 'CUDA required'
    while True:
        (free, _) = torch.cuda.mem_get_info()
        if free / 2 ** 30 >= 1.8 and psutil.virtual_memory().available / 2 ** 30 >= 2:
            return
        progress('waiting_for_gpu_memory', next_stage=stage, free_gpu_gib=free / 2 ** 30)
        time.sleep(15)

def classify(con: sqlite3.Connection, stage: str, limit: int=0) -> None:
    """Stream resume-safe CUDA classification with no truncation counted as valid."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    wait_resource(stage)
    model_path = NLI if stage == 'nli' else ABSA
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32).eval().to('cuda')
    assert all((p.device.type == 'cuda' for p in model.parameters()))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=False)
    labels = {str(v).lower(): int(k) for (k, v) in model.config.id2label.items()}
    predicate = 'nli_label IS NULL' if stage == 'nli' else "nli_label IN ('positive','negative') AND candidate_label IS NULL"
    total = con.execute('SELECT COUNT(*) FROM jobs WHERE ' + predicate).fetchone()[0]
    done = 0
    targets = {s[0]: s[2] for s in SPECS}
    started = time.monotonic()
    while True:
        rows = con.execute('SELECT job_id,facet,evidence,aspect_term,nli_label FROM jobs WHERE ' + predicate + ' ORDER BY job_id LIMIT ?', (COMMIT_CONDITIONS,)).fetchall()
        if not rows:
            break
        pending = []
        probabilities = []
        too_long = []
        for (jid, facet, text, term, old_label) in rows:
            hypotheses = [f'The writer evaluates {targets[facet]}.', f'The writer expresses a favorable opinion about {targets[facet]}.', f'The writer expresses an unfavorable opinion about {targets[facet]}.'] if stage == 'nli' else [term]
            for hypothesis in hypotheses:
                pending.append((text, hypothesis))
        tokenized = tokenizer([x[0] for x in pending], [x[1] for x in pending], truncation=False)
        too_long = [len(ids) > MAX_LENGTH for ids in tokenized['input_ids']]
        encoded = [{k: values[i] for (k, values) in tokenized.items()} for i in range(len(pending))]
        for (i, overlong) in enumerate(too_long):
            if overlong:
                encoded[i] = dict(tokenizer(*pending[i], truncation='only_first', max_length=MAX_LENGTH))
        for offset in range(0, len(pending), BATCH):
            inputs = tokenizer.pad(encoded[offset:offset + BATCH], padding=True, return_tensors='pt').to('cuda')
            try:
                with torch.inference_mode():
                    scores = model(**inputs).logits.float().softmax(-1).cpu().tolist()
            except torch.cuda.OutOfMemoryError:
                raise RuntimeError('Shared GPU exhausted; committed shards retained; resume this same worker later')
            probabilities.extend(scores)
        for (i, (jid, facet, text, term, old_label)) in enumerate(rows):
            if stage == 'nli':
                (scope, pos, neg) = [probabilities[3 * i + k][labels['entailment']] for k in range(3)]
                truncated = any(too_long[3 * i:3 * i + 3])
                decision = label(scope, pos, neg, truncated)
                con.execute('UPDATE jobs SET scope=?,positive=?,negative=?,nli_label=?,truncated=? WHERE job_id=?', (scope, pos, neg, decision, int(truncated), jid))
            else:
                p = probabilities[i]
                (pos, neg, neutral) = (p[labels['positive']], p[labels['negative']], p[labels['neutral']])
                prediction = max([('positive', pos), ('negative', neg), ('neutral', neutral)], key=lambda x: x[1])
                accepted = old_label if not too_long[i] and prediction[0] == old_label and (prediction[1] >= THRESHOLD) else 'unresolved'
                con.execute('UPDATE jobs SET absa_positive=?,absa_negative=?,absa_neutral=?,candidate_label=? WHERE job_id=?', (pos, neg, neutral, accepted, jid))
        con.commit()
        done += len(rows)
        progress(stage + '_cuda', committed_this_stage=done, pending_at_stage_start=total, elapsed_seconds=round(time.monotonic() - started, 1), device='cuda', batch=BATCH, total_committed_nli=con.execute('SELECT COUNT(*) FROM jobs WHERE nli_label IS NOT NULL').fetchone()[0], total_committed_absa=con.execute('SELECT COUNT(*) FROM jobs WHERE candidate_label IS NOT NULL').fetchone()[0])
        if limit and done >= limit:
            break
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

def aggregate(con: sqlite3.Connection) -> None:
    """Count unique source documents, not sentence repetitions, by tract-year.

    These are unvalidated machine-candidate counts; they never certify the
    >=90% qualified measurement gate. Mixed within-document opinions are kept.
    """
    import pandas as pd
    con.execute('ATTACH DATABASE ? AS source', (str(SOURCE / 'restricted/subjective_sources.sqlite'),))
    query = "WITH candidate AS (\n      SELECT text_sha,facet,\n        MAX(candidate_label='positive') AS pos,MAX(candidate_label='negative') AS neg\n      FROM jobs WHERE candidate_label IN ('positive','negative') GROUP BY text_sha,facet\n    ), refs AS (\n      SELECT review_hash AS record_id,'google_review' AS role,tract,year,text_sha\n      FROM source.google_reviews WHERE eligible=1\n      UNION ALL\n      SELECT photo_hash,'flickr_author_description',tract,year,text_sha FROM source.flickr_descriptions\n    ) SELECT r.record_id,r.role,r.tract,r.year,c.facet,c.pos,c.neg\n      FROM candidate c JOIN refs r ON c.text_sha=r.text_sha"
    docs = pd.read_sql_query(query, con)
    docs.to_parquet(ROOT / 'restricted/MACHINE_CANDIDATE_DOCUMENTS.parquet', index=False)
    if len(docs):
        summary = docs.groupby(['facet', 'year', 'tract'], as_index=False).agg(candidate_documents=('record_id', 'size'), positive=('pos', 'sum'), negative=('neg', 'sum'))
        summary['candidate_net_balance'] = (summary.positive - summary.negative) / summary.candidate_documents
        summary['qualified_S'] = False
        summary.to_parquet(ROOT / 'MACHINE_CANDIDATE_TRACT_YEAR.parquet', index=False)
        coverage = summary.groupby(['facet', 'year']).agg(candidate_supported_tracts=('tract', 'nunique')).reset_index()
        coverage['denominator'] = 801
        coverage['candidate_support_pct'] = 100 * coverage.candidate_supported_tracts / 801
        coverage['qualified_OS_pairs'] = 0
        coverage.to_csv(ROOT / 'MACHINE_CANDIDATE_YEAR_COVERAGE.csv', index=False)
    con.execute('DETACH DATABASE source')
    save('COMPLETION.json', {'conditions': con.execute('SELECT COUNT(*) FROM jobs').fetchone()[0], 'candidate_source_documents': len(docs), 'final_S_or_D': False, 'local_validity_verified': False, 'health_training': False, 'proxy_analysis': True, 'formal': False})
    progress('machine_screening_complete_not_final_measurement', candidate_source_documents=len(docs))

def main() -> None:
    """Own one exclusive process, record code and environment, resume committed work."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--nli-limit', type=int, default=0, help='Bounded real-source engineering smoke check; not a finished run')
    args = parser.parse_args()
    import psutil
    import torch
    import transformers
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lock = ROOT / 'run.lock'
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'create_time': psutil.Process().create_time()}, stream)
    try:
        save('EXECUTION.json', {'python': os.sys.version, 'torch': torch.__version__, 'transformers': transformers.__version__, 'cuda': torch.version.cuda, 'seed': SEED, 'batch': BATCH, 'dtype': 'float32', 'script_sha256': digest(Path(__file__)), 'neural_cpu_fallback': False, 'tokenization': 'original slow, once then pad', 'commit_conditions': COMMIT_CONDITIONS, 'acceleration_evidence': 'ACCELERATION_BENCHMARK.json; 80 real cases, all threshold decisions unchanged', 'source_roles': ['google_review', 'flickr_author_description'], 'images': 'previous content vectors reused downstream; image alone does not supply author valence', 'video': 'not attributed to tracts before route qualification', 'final_S_or_D': False})
        con = connect()
        objectives()
        prepare(con)
        if not args.prepare_only:
            classify(con, 'nli', args.nli_limit)
            classify(con, 'absa')
            if not args.nli_limit:
                aggregate(con)
            else:
                progress('bounded_real_source_smoke_complete', nli_limit=args.nli_limit, final_S_or_D=False, health_training=False)
        con.close()
    except Exception as exc:
        save('failure.json', {'error': repr(exc), 'pid': os.getpid(), 'updated': time.strftime('%Y-%m-%d %H:%M:%S')})
        raise
    finally:
        lock.unlink()
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
