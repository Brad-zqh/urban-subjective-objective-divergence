"""Separate public-context enrichment: development extension, not validation."""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from run_trial_models import ROOT, PRIOR, vlm, save_json
import torch

def prepare() -> None:
    """Select by outdoor-object mentions, never positive/negative prediction."""
    source = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/tmp/google_text_content_v201/google_text_inputs.sqlite'))
    sql = "SELECT r.review_hash,r.content_sha256,c.text_lower,r.health_reference_year,\n                    p.tract_geoid_native,p.boundary_vintage\n             FROM records r JOIN contents c USING(content_sha256)\n             JOIN place_year p ON p.place_hash=r.place_hash AND p.health_reference_year=r.health_reference_year\n             WHERE p.tract_geoid_native IS NOT NULL\n               AND length(c.text_lower) BETWEEN 30 AND 1600\n               AND (c.text_lower LIKE '%sidewalk%' OR c.text_lower LIKE '%lakefront%'\n                    OR c.text_lower LIKE '%public park%' OR c.text_lower LIKE '%neighborhood%'\n                    OR c.text_lower LIKE '%walking trail%')\n             ORDER BY r.review_hash LIMIT 16"
    cases = []
    with sqlite3.connect(source.as_uri() + '?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        for (rid, sha, text, year, tract, vintage) in db.execute(sql):
            assert hashlib.sha256(text.encode()).hexdigest() == sha
            cases.append({'case_id': 'context_' + rid[:20], 'arm': 'context_enriched_text', 'document_id': 'google:' + rid, 'platform': 'google_text', 'text': text, 'text_sha256': sha, 'image_path': None, 'year': year, 'tract_geoid_native': tract, 'boundary_vintage': vintage})
    assert len(cases) == 16
    target = ROOT / 'restricted/context_inputs.jsonl'
    with target.open('w', encoding='utf-8') as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + '\n')
    save_json(ROOT / 'context_sample_manifest.json', {'cases': len(cases), 'source': str(source), 'sql': sql, 'selected_on_polarity': False, 'selected_on_outdoor_object_mentions': True, 'development_extension_after_initial_run': True, 'independent_validation': False, 'input_sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'health_outcome_read': False})
    print(json.dumps({'context_cases': len(cases)}), flush=True)

def infer() -> None:
    """Run the identical frozen prompt on the separate extension sample."""
    lock = ROOT / 'inference.lock.json'
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'stage': 'context_vlm'}, stream)
    try:
        torch.set_num_threads(2)
        torch.manual_seed(20261018)
        torch.cuda.reset_peak_memory_stats()
        cases = [json.loads(line) for line in (ROOT / 'restricted/context_inputs.jsonl').read_text(encoding='utf-8').splitlines()]
        topics = json.loads((PRIOR / 'topic_ontology.json').read_text(encoding='utf-8'))
        started = time.perf_counter()
        report = vlm(cases, topics, 0)
        report.update(stage='context_vlm', device='cuda', seconds_total=time.perf_counter() - started, peak_torch_allocated_gib=torch.cuda.max_memory_allocated() / 1024 ** 3, peak_torch_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3, human_labels=0, independent_validation=False, health_outcome_read=False, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), proxy_analysis=True, formal=False)
        save_json(ROOT / 'context_vlm_execution.json', report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        lock.unlink()
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'infer'])
    {'prepare': prepare, 'infer': infer}[parser.parse_args().stage]()
