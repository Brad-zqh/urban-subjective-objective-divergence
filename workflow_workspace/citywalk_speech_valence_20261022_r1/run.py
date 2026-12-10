"""Frozen NLI+ABSA on existing time-stamped ASR, not new transcription or S.

No keyword admission, no context concatenation across VAD gaps, no author or
geographic attribution from a title/API point. Python >=3.10, existing Conda.
"""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')

def module(name: str, path: Path) -> Any:
    """Read a local frozen implementation; no remote custom code."""
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value
social = module('frozen_social_for_speech', BASE / 'social_fulltext_valence_20261022_r1/run.py')
social.ROOT = ROOT
engine = social.engine
engine.ROOT = ROOT
SOURCES = [BASE / name / 'restricted/TRANSCRIPT_CANDIDATES.parquet' for name in ['citywalk_speech_20261020_r1', 'citywalk_speech_enriched_20261020_r2']]

def prepare(con: Any) -> dict:
    """Freeze all 86 existing transcripts and retain source/ASR diagnostic roles."""
    import pandas as pd
    from transformers import AutoTokenizer
    refs = []
    for path in SOURCES:
        part = pd.read_parquet(path)
        part['source_batch'] = path.parents[1].name
        part['source_path'] = str(path)
        part['text_sha'] = part.text.map(lambda s: __import__('hashlib').sha256(s.encode('utf-8')).hexdigest())
        refs.append(part)
    refs = pd.concat(refs, ignore_index=True)
    if len(refs) != 86 or refs.segment_id.duplicated().any():
        raise ValueError('Expected 1+85 distinct frozen ASR segments')
    assert refs.measurement_tract.isna().all()
    assert not refs.author_speech_verified.any() and (not refs.valid_subjective_valence.any())
    if not (refs.video_end_s > refs.video_start_s).all():
        raise ValueError('Invalid raw video interval')
    contract = dict(driver_sha256=engine.digest(Path(__file__)), engine_sha256=engine.digest(Path(engine.__file__)), social_driver_sha256=engine.digest(Path(social.__file__)), core_sha256=engine.digest(engine.CORE), source_sha256={str(p): engine.digest(p) for p in SOURCES}, segments=len(refs), unique_texts=refs.text_sha.nunique(), no_keyword_admission=True, no_asr_context_concatenation=True, aspects={s[0]: s[2] for s in engine.SPECS}, seed=engine.SEED, batch=engine.BATCH, dtype='float32', scope_min=engine.THRESHOLD, polarity_min=engine.THRESHOLD, margin=engine.MARGIN, max_length=512, slow_tokenizer=True, nli_sha256={p.name: engine.digest(p) for p in engine.NLI.iterdir() if p.is_file()}, absa_sha256={p.name: engine.digest(p) for p in engine.ABSA.iterdir() if p.is_file()}, route_attribution=False, author_speech_verified=False, final_S_or_D=False, health_training=False)
    if (ROOT / 'CONTRACT.json').exists():
        if json.loads((ROOT / 'CONTRACT.json').read_text(encoding='utf-8')) != contract:
            raise ValueError('Frozen ASR/model/code changed; do not mix runs')
    else:
        social.save('CONTRACT.json', contract)
    refs.to_parquet(ROOT / 'restricted/SOURCE_SEGMENTS.parquet', index=False)
    tok = AutoTokenizer.from_pretrained(engine.NLI, local_files_only=True, use_fast=False)
    for row in refs[['text_sha', 'text']].drop_duplicates().sort_values('text_sha').itertuples(index=False):
        for (facet, _, target, pattern, *_) in engine.SPECS:
            for hyp in social.hypothesis(target):
                if len(tok(row.text, hyp, truncation=False)['input_ids']) > 512:
                    raise ValueError('Existing ASR fragment unexpectedly >512; explicit window plan required')
            match = re.search('\\b(?:' + pattern + ')\\b', row.text, re.I)
            query = match.group() if match else target
            jid = social.job_id(row.text_sha, facet, 0, len(row.text), query)
            con.execute('INSERT OR IGNORE INTO jobs(job_id,text_sha,facet,start,end,evidence,aspect_term) VALUES (?,?,?,?,?,?,?)', (jid, row.text_sha, facet, 0, len(row.text), row.text, query))
    con.commit()
    count = con.execute('SELECT count(*) FROM jobs').fetchone()[0]
    assert count == 10 * refs.text_sha.nunique()
    social.save('INPUT_MANIFEST.json', dict(segments=len(refs), unique_texts=int(refs.text_sha.nunique()), conditions=count, publication_year_not_capture_year=True, all_aspects=True, explicitly_targeted_query_or_implicit_query=True, implicit_absa_not_locally_validated=True))
    return contract

def aggregate(con: Any) -> None:
    """Keep every segment-aspect label, including unresolved and ASR exclusions."""
    import pandas as pd
    refs = pd.read_parquet(ROOT / 'restricted/SOURCE_SEGMENTS.parquet')
    jobs = pd.read_sql_query('SELECT * FROM jobs', con)
    result = refs.merge(jobs, on='text_sha', validate='many_to_many')
    assert len(result) == len(refs) * 10 and (not result.duplicated(['segment_id', 'facet']).any())
    result['asr_diagnostics_pass'] = ~(result.low_logprob_diagnostic | result.repetitive_diagnostic | result.token_limit_reached)
    result['machine_polarity_candidate'] = result.candidate_label.isin(['positive', 'negative'])
    result['qualified_S'] = False
    result.to_parquet(ROOT / 'restricted/SEGMENT_ASPECT_SCREEN.parquet', index=False)
    candidates = result[result.machine_polarity_candidate].copy()
    candidates.to_parquet(ROOT / 'restricted/POLARITY_CANDIDATES.parquet', index=False)
    result.groupby(['source_batch', 'facet', 'candidate_label'], as_index=False).size().to_csv(ROOT / 'ASPECT_STATUS_COUNTS.csv', index=False, encoding='utf-8')
    social.save('COMPLETION.json', dict(completed=time.strftime('%Y-%m-%d %H:%M:%S'), segments=len(refs), conditions=len(jobs), segment_aspects=len(result), machine_polarity_candidates=len(candidates), candidate_segments=int(candidates.segment_id.nunique()), candidate_asr_diagnostic_pass=int(candidates.asr_diagnostics_pass.sum()), nli_labels=dict(con.execute('SELECT nli_label,count(*) FROM jobs GROUP BY nli_label')), candidate_labels=dict(con.execute('SELECT candidate_label,count(*) FROM jobs GROUP BY candidate_label')), output_sha256=engine.digest(ROOT / 'restricted/SEGMENT_ASPECT_SCREEN.parquet'), neural_device='cuda', neural_cpu_fallback=False, new_asr_performed=False, author_verified=False, validated_routes=0, tract_year_support_added=0, qualified_S=False, proxy_analysis=True, formal=False, health_training=False))
    social.progress('speech_polarity_screen_complete_not_qualified_S', conditions=len(jobs), candidate_segment_aspects=len(candidates))

def main() -> None:
    """Own one exclusive GPU classification run; preserve all existing ASR outputs."""
    import psutil
    import torch
    profile = module('frozen_speech_valence_determinism', BASE / 'reproducibility_20261020_r1/deterministic_inference.py')
    settings = profile.configure_local_inference(engine.SEED)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU neural fallback')
    (ROOT / 'restricted').mkdir(parents=True, exist_ok=True)
    if (ROOT / 'COMPLETION.json').exists():
        raise FileExistsError('Already completed; do not duplicate')
    lock = ROOT / 'run.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(dict(pid=os.getpid(), create_time=psutil.Process().create_time(), argv=sys.argv)).encode())
    con = None
    try:
        social.progress('preparing_existing_asr_all_ten_aspects')
        con = engine.connect()
        prepare(con)
        social.save('EXECUTION.json', dict(settings=settings, device='cuda', torch=torch.__version__, batch=engine.BATCH, dtype='float32', engine_sha256=engine.digest(Path(engine.__file__)), no_asr_rerun=True, health_training=False))
        if not (ROOT / 'REPRODUCIBILITY_PROBE.json').exists():
            social.probe(con)
        engine.classify(con, 'nli')
        engine.classify(con, 'absa')
        con.execute("UPDATE jobs SET candidate_label='unresolved' WHERE candidate_label IS NULL AND nli_label='unresolved'")
        con.commit()
        aggregate(con)
    except Exception as exc:
        social.save('failure.json', dict(error=repr(exc), updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        raise
    finally:
        if con is not None:
            con.close()
        os.close(fd)
        lock.unlink()
if __name__ == '__main__':
    main()
