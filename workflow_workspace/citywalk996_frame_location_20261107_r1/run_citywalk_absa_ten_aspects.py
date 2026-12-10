"""Resume the frozen ten-aspect NLI/ABSA screen on exact Citywalk speech windows."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from run_cityscapes_frame_features import commit_headroom
from run_citywalk_local_modalities import save_json, save_rows
ROOT = Path(__file__).resolve().parent
HISTORY = ROOT.parent / 'citywalk_speech_valence_20261022_r1'
RUN = ROOT / 'citywalk_absa_ten_aspects_local_only'
ASR = ROOT / 'CITYWALK_ASR_TURBO_LOCAL_ONLY.jsonl'
STATUS = ROOT / 'CITYWALK_ABSA_TEN_ASPECT_STATUS_NO_PRIVATE_DATA.json'
LOCK = ROOT / 'citywalk_absa_ten_aspects.lock'

def module(path):
    spec = importlib.util.spec_from_file_location('frozen_' + path.parent.name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

def input_refs(path=ASR):
    with path.open(encoding='utf-8') as file:
        for line in file:
            window = json.loads(line)
            assert window['recipe'] == 'citywalk-silero05-whisper-turbo-fp16-10s-v1'
            assert window['independently_verified'] is False
            for segment in window['segments']:
                text = segment['text']
                if not text:
                    continue
                (lo, hi) = (segment['start_s'], segment['end_s'])
                assert 0 <= lo < hi <= window['audio_end_s'] - window['audio_start_s'] + 1e-06
                ref = {k: window[k] for k in ('video_id', 'source_sha256', 'video_stream', 'decoded_pts', 'time_base', 'source_pcm16_sha256')}
                ref.update(video_start_s=window['audio_start_s'] + lo, video_end_s=window['audio_start_s'] + hi, text_sha=hashlib.sha256(text.encode('utf-8')).hexdigest(), source_role='unknown_speaker', qualified_S=False)
                yield (ref, text)

def reuse_conditions(con, paths):
    fields = ('scope', 'positive', 'negative', 'nli_label', 'truncated', 'absa_positive', 'absa_negative', 'absa_neutral', 'candidate_label')
    identity = ('job_id', 'text_sha', 'facet', 'start', 'end', 'evidence', 'aspect_term')
    matches = ' AND '.join((f'p.{field}=jobs.{field}' for field in identity))
    matches += ' AND p.nli_label IS NOT NULL AND p.candidate_label IS NOT NULL'
    reused = 0
    for path in paths:
        con.execute('ATTACH DATABASE ? AS previous', (path.resolve().as_uri() + '?mode=ro&immutable=1',))
        try:
            cursor = con.execute(f"UPDATE jobs SET ({','.join(fields)}) =\n                (SELECT {','.join(('p.' + f for f in fields))} FROM previous.jobs p WHERE {matches})\n                WHERE nli_label IS NULL AND EXISTS (SELECT 1 FROM previous.jobs p WHERE {matches})")
            reused += cursor.rowcount
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.execute('DETACH DATABASE previous')
    return reused

def run(*, asr_path=ASR, run_dir=RUN, status_path=STATUS, reuse_databases=()):
    if commit_headroom() < 5 * 2 ** 30:
        raise RuntimeError('commit_memory_gate')
    run_dir.mkdir(exist_ok=True)
    cache = run_dir / 'cache'
    cache.mkdir(exist_ok=True)
    for key in ('HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME', 'NUMBA_CACHE_DIR', 'CUDA_CACHE_PATH'):
        os.environ[key] = str(cache)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    frozen = module(HISTORY / 'run.py')
    engine = frozen.engine
    social = frozen.social
    contract = json.loads((HISTORY / 'CONTRACT.json').read_text(encoding='utf-8'))
    for (field, path) in (('driver_sha256', Path(frozen.__file__)), ('engine_sha256', Path(engine.__file__)), ('social_driver_sha256', Path(social.__file__)), ('core_sha256', engine.CORE)):
        assert engine.digest(path) == contract[field]
    for (family, directory) in (('nli', engine.NLI), ('absa', engine.ABSA)):
        for (name, expected) in contract[family + '_sha256'].items():
            assert engine.digest(directory / name) == expected
    assert (engine.BATCH, engine.SEED, engine.THRESHOLD, engine.MARGIN) == (contract['batch'], contract['seed'], contract['scope_min'], contract['margin'])
    assert {row[0]: row[2] for row in engine.SPECS} == contract['aspects']
    social.ROOT = engine.ROOT = run_dir
    import torch
    from transformers import AutoTokenizer
    determinism = module(ROOT.parent / 'reproducibility_20261020_r1' / 'deterministic_inference.py')
    determinism.configure_local_inference(engine.SEED)
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 6 * 2 ** 30:
        raise RuntimeError('cuda_resource_gate')
    refs = list(input_refs(asr_path))
    texts = {ref['text_sha']: text for (ref, text) in refs}
    assert len(refs) > 0
    tokenizer = AutoTokenizer.from_pretrained(engine.NLI, local_files_only=True, use_fast=False)
    con = engine.connect()
    try:
        jobs = {}
        for (digest, text) in texts.items():
            for (facet, _, target, pattern, *_) in engine.SPECS:
                for hypothesis in social.hypothesis(target):
                    assert len(tokenizer(text, hypothesis, truncation=False)['input_ids']) <= engine.MAX_LENGTH
                match = re.search('\\b(?:' + pattern + ')\\b', text, re.I)
                term = match.group() if match else target
                job_id = social.job_id(digest, facet, 0, len(text), term)
                jobs[digest, facet] = job_id
                con.execute('INSERT OR IGNORE INTO jobs(job_id,text_sha,facet,start,end,evidence,aspect_term) VALUES (?,?,?,?,?,?,?)', (job_id, digest, facet, 0, len(text), text, term))
        con.commit()
        del tokenizer
        assert con.execute('SELECT COUNT(*) FROM jobs').fetchone()[0] == len(jobs)
        reused = reuse_conditions(con, reuse_databases)
        nli = con.execute('SELECT COUNT(*) FROM jobs WHERE nli_label IS NULL').fetchone()[0]
        if nli and (not (run_dir / 'REPRODUCIBILITY_PROBE.json').exists()):
            social.probe(con)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        if nli:
            engine.classify(con, 'nli')
            gc.collect()
            torch.cuda.empty_cache()
        absa = con.execute("SELECT COUNT(*) FROM jobs WHERE nli_label IN ('positive','negative') AND candidate_label IS NULL").fetchone()[0]
        if absa:
            engine.classify(con, 'absa')
        con.execute("UPDATE jobs SET candidate_label='unresolved' WHERE candidate_label IS NULL AND nli_label='unresolved'")
        con.commit()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        values = dict(con.execute('SELECT job_id,candidate_label FROM jobs'))
        assert len(values) == len(jobs) and all(values.values())
        result = [{**ref, 'facet': facet, 'candidate_label': values[jobs[ref['text_sha'], facet]]} for (ref, _) in refs for facet in contract['aspects']]
        assert len(result) == 10 * len(refs)
        save_rows(run_dir / 'SEGMENT_ASPECT_CANDIDATES_LOCAL_ONLY.jsonl', result)
        labels = Counter((r['candidate_label'] for r in result))
        status = dict(UTC=datetime.now(timezone.utc).isoformat(), stage='bounded_complete', segments=len(refs), unique_texts=len(texts), segment_aspect_rows=len(result), new_nli_conditions=nli, new_absa_forward_conditions=absa, reused_conditions=reused, candidate_labels=dict(labels), device=torch.cuda.get_device_name(0), wall_classify_s=round(seconds, 3), peak_cuda_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2 ** 20, 2), qualified_S_rows=0, external_calls=0)
        save_json(status_path, status)
        print(json.dumps(status))
    finally:
        con.close()
if __name__ == '__main__':
    with LOCK.open('x', encoding='utf-8') as lease:
        lease.write(str(os.getpid()))
    try:
        if sys.argv[1:] == ['--additional-windows-pilot']:
            from run_citywalk_asr_turbo_q1 import PILOT_OUT
            run(asr_path=PILOT_OUT, run_dir=ROOT / 'citywalk_absa_additional_pilot_local_only', status_path=ROOT / 'CITYWALK_ABSA_ADDITIONAL_WINDOWS_PILOT_STATUS_NO_PRIVATE_DATA_20261109.json')
        elif sys.argv[1:]:
            raise SystemExit('expected --additional-windows-pilot or no arguments')
        else:
            run()
    finally:
        LOCK.unlink()
