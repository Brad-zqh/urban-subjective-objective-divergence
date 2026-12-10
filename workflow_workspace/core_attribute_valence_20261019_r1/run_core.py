"""One attribute per theme: reproducible CUDA development extraction, not validation."""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
from collections import Counter
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import time
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PROJECT = Path(_release_path('PROJECT_ROOT', '.'))
RUNTIME = BASE / 'valence_targeted_20261019_r1/run_targeted.py'
DB = PROJECT / 'workstreams/RQ2_model/tmp/google_text_content_v201/google_text_inputs.sqlite'
VIDEO = Path(_release_path('EXTERNAL_ASSET_ROOT', 'Chicago_citywalk_quality_index_20261015.csv'))
PHYSICAL = BASE / 'data_completion_20261019_r1/EXPANDED_PHYSICAL_COMPONENT_CANDIDATE.parquet'
KEYS = ['tract_geoid_native', 'health_reference_year', 'boundary_vintage']
SPECS = [('vegetation', '植被环境', 'vegetation and trees in public outdoor places', 'trees?|greenery|vegetation|gardens?|green space', 'd1_obj_natural_green_fraction', 'd1_obj_natural_green_fraction_available', 1, '植被供给代理，不含水岸或自动推断喜爱'), ('openness', '室外开敞', 'the openness or enclosure of public outdoor space', 'open space|spacious|enclosed|openness', 'gsv_sky', 'visible_openness_supported', 0, '天空比例不等于普遍有利度；保留时间代理'), ('walking_route', '步行路线连通', 'the continuity and connectivity of public outdoor walking routes', 'walk|walking|trail|path|sidewalk', 'expanded_d3_obj_largest_component_node_share', None, 1, '网络连通代理，不等同过街安全或整体游览满意度'), ('crime_safety', '犯罪威胁安全', 'personal safety specifically from crime, assault, robbery or threatening behavior outdoors', 'safe|unsafe|crime|robbery|assault|threat|scary', 'd4_admin_interpersonal_reported_records_per_km2', 'd4_admin_interpersonal_reported_records_per_km2_available', -1, '报告事件不是完整犯罪风险；排除过街/恐高/新冠/掉落物'), ('cleanliness', '公共室外清洁', 'the cleanliness or litter in public outdoor streets and spaces', 'clean|dirty|trash|litter|garbage|filthy', 'd5_admin_311_litter_event_density_per_km2', 'd5_admin_311_litter_event_density_per_km2_available', -1, '311报告负担不是实际垃圾密度，不与旧卫生类别拼接'), ('activity_opportunity', '公共活动机会', 'the availability of opportunities for outdoor public activities', 'activities|activity|events?|playground|recreation', 'expanded_d6_obj_opportunity_density_per_km2', None, 1, '机会供给不是社会凝聚或实际交往'), ('thermal_comfort', '户外热感', 'unpleasant outdoor summer heat or comfortable cool outdoor conditions', 'hot|heat|cool|temperature|sweltering', 'd7_obj_lst_summer_mean_c', 'd7_obj_lst_summer_mean_c_available', -1, '仅夏季热暴露有利度代理；地表温度不是人体热感'), ('air_quality', '空气污染体验', 'outdoor air pollution from smoke or vehicle exhaust', 'pollution|polluted|smog|exhaust|smoke|air quality', 'd8_obj_pm25_idw_concentration', 'd8_obj_pm25_idw_concentration_available', -1, '单一PM2.5代理；异味不等于颗粒物'), ('quietness', '室外安静', 'the quietness or excessive noise of the outdoor environment', 'quiet|noise|noisy|peaceful|loud', 'd9_obj_share_ge55_dba', 'd9_obj_share_ge55_dba_available', -1, '基准年噪声暴露，不能伪作连续年度观测'), ('vehicle_exposure', '道路车流负担', 'the burden of moving motor vehicle traffic on public roads', 'traffic|cars?|vehicles?|busy road', 'city_clipped_aadt_length_weighted_product', 'city_clipped_city_support_ge1pct', -1, '道路车流不是拥堵/事故风险；产品年不是实测年')]
SPEC = {s[0]: s for s in SPECS}

def digest(path: Path) -> str:
    """Stream a file hash, without loading an entire source into RAM."""
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda : stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def fingerprint(value: object) -> str:
    """Hash canonical JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def save(path: Path, value: object) -> None:
    """Atomically checkpoint one UTF-8 JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def read_cases(path: Path) -> list[dict]:
    """Read JSONL with explicit encoding."""
    return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines()]

def attribute_guard(facet: str, evidence: str) -> bool:
    """Apply frozen attribute-specific evidence rules, not sentiment labels."""
    if facet == 'crime_safety':
        return bool(re.search('\\b(?:crimes?|assault\\w*|robber\\w*|mug\\w*|shoot\\w*|gun\\w*|gang\\w*|harass\\w*|threat\\w*|attack\\w*|stolen|steal\\w*|theft|violent|violence)\\b', evidence, re.I))
    if facet == 'vehicle_exposure':
        return bool(re.search('\\b(?:traffic|road|street|driving|moving vehicles|motorists)\\b', evidence, re.I)) and (not bool(re.search('\\b(?:repair|dealership|mechanic)\\b', evidence, re.I)))
    return True

def signed_label(scope: float, positive: float, negative: float, truncated: bool=False) -> str:
    """Fixed screening thresholds; probabilities are not calibrated intensity."""
    if truncated or scope < 0.7:
        return 'unresolved'
    if positive >= 0.7 and positive - negative >= 0.2:
        return 'positive'
    if negative >= 0.7 and negative - positive >= 0.2:
        return 'negative'
    return 'unresolved'

def prepare() -> None:
    """Freeze sentiment-blind strata and explicitly separate reused regressions."""
    import pandas as pd
    destination = ROOT / 'restricted/cases.jsonl'
    if destination.exists():
        raise FileExistsError('Frozen inputs exist; use GPU stages to resume')
    cohort_path = BASE / 'valence_coverage_20261019_r1/restricted/cohort.jsonl'
    prior_path = BASE / 'valence_targeted_20261019_r1/restricted/cases.jsonl'
    cohort = read_cases(cohort_path)
    prior = read_cases(prior_path)
    cases = []
    for (key, *_) in SPECS:
        group = sorted((c for c in cohort if c['topic'] == key), key=lambda c: c['rank_sha256'])[:12]
        cases.extend((dict(c, origin='existing_sentiment_blind_frame', case_id='core_' + c['case_id']) for c in group))
        parent = next((c['parent_topic'] for c in cohort if c['topic'] == key))
        for platform in ['google', 'flickr']:
            group = [c for c in prior if c.get('image_path') and c['platform'].startswith(platform) and (c['topic'] == parent) and (c.get('origin') != 'matched_text_ablation')]
            unique = {c['document_id']: c for c in sorted(group, key=lambda c: fingerprint(c['case_id']))}
            cases.extend((dict(c, topic=key, case_id='reg_' + key + '_' + fingerprint(c['case_id'])[:16], origin='reused_real_image_regression') for c in list(unique.values())[:2]))
    video = pd.read_csv(VIDEO, keep_default_na=False, dtype=str)
    complete = video[video.media_status.eq('complete')].drop_duplicates('video_id')
    videos_considered = 0
    for row in complete.to_dict('records'):
        if not Path(row['media_path']).is_file():
            continue
        videos_considered += 1
        text = row.get('description', '').strip()
        if not 40 <= len(text) <= 6000:
            continue
        for (key, _, _, words, *_) in SPECS:
            if re.search('\\b(?:' + words + ')\\b', text, re.I):
                cases.append(dict(case_id='vid_' + key + '_' + row['video_id'], topic=key, document_id='youtube_description:' + row['video_id'], platform='youtube_author_description', text=text, image_path=None, origin='video_description_pool', video_id=row['video_id'], publication_date=row.get('published_at_utc'), recording_date=row.get('recording_date_utc'), year=None, tract_geoid_native=None, boundary_vintage=None, route_validated=False, media_path=row['media_path']))
    retained = [c for c in cases if c['origin'] != 'video_description_pool']
    for key in SPEC:
        group = sorted((c for c in cases if c['origin'] == 'video_description_pool' and c['topic'] == key), key=lambda c: fingerprint(c['document_id']))
        retained.extend((dict(c, origin='video_author_description_probe') for c in group[:3]))
    source = PROJECT / 'workstreams/RQ1_measurement/tmp/multimodal_full_v1'
    assoc_path = source / 'google_segmentation_full_associations_restricted.csv'
    tasks_path = source / 'google_segmentation_full_tasks_restricted.csv'
    assoc = pd.read_csv(assoc_path, dtype=str)
    tasks = pd.read_csv(tasks_path, dtype=str)
    paths = dict(zip(tasks.image_unit_hash, tasks.local_image_path))
    by_review = assoc.sort_values('image_unit_hash').groupby('review_key_hash').image_unit_hash.first().to_dict()
    with sqlite3.connect(DB.as_uri() + '?mode=ro', uri=True) as conn:
        conn.execute('PRAGMA query_only=ON')
        for case in retained:
            if case['origin'] == 'existing_sentiment_blind_frame':
                path = paths.get(by_review.get(case['document_id'].split(':', 1)[1]))
                if path and Path(path).is_file():
                    case['image_path'] = path
            if case['document_id'].startswith('google:') and case.get('place_hash'):
                row = conn.execute('SELECT tract_geoid_native,boundary_vintage FROM place_year WHERE place_hash=? AND health_reference_year=?', (case['place_hash'], case['year'])).fetchone()
                if row:
                    case.update(tract_geoid_native=str(row[0]), boundary_vintage=int(row[1]))
            case['name'] = SPEC[case['topic']][1]
            case['aspect'] = SPEC[case['topic']][2] + '. ' + SPEC[case['topic']][7]
            case['text_sha256'] = hashlib.sha256(case['text'].encode()).hexdigest()
            case['image_sha256'] = digest(Path(case['image_path'])) if case.get('image_path') else None
    assert len({c['case_id'] for c in retained}) == len(retained)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(''.join((json.dumps(c, ensure_ascii=False) + '\n' for c in retained)), encoding='utf-8')
    manifest = dict(conditions=len(retained), documents=len({c['document_id'] for c in retained}), image_conditions=sum((bool(c.get('image_path')) for c in retained)), origins=dict(Counter((c['origin'] for c in retained))), platforms=dict(Counter((c['platform'] for c in retained))), video_complete_files_considered=videos_considered, source_video_index_sha256=digest(VIDEO), source_cohort_sha256=digest(cohort_path), source_regression_sha256=digest(prior_path), association_sha256=digest(assoc_path), image_tasks_sha256=digest(tasks_path), cases_sha256=digest(destination), source_code_sha256=digest(Path(__file__)), independent_validation=False, human_labels=0, health_outcomes_loaded=False, proxy_analysis=True, formal=False)
    save(ROOT / 'sample_manifest.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)

def load_runtime():
    """Reuse inspected frozen GPU implementation without modifying prior outputs."""
    spec = importlib.util.spec_from_file_location('core_frozen_gpu', RUNTIME)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    runtime.ROOT = ROOT
    runtime.legacy.ROOT = ROOT
    runtime.legacy.SHORT = {key: s[2] for (key, s) in SPEC.items()}
    runtime.PROMPT += '\nCrime safety requires explicit crime, assault, robbery, harassment or threat evidence; generic unsafe is insufficient. Never treat traffic danger, heights, loose signs or COVID as crime. Traffic exposure concerns moving vehicles on public roads, not parked/repair vehicles. Do not substitute general beauty, attraction ratings, service quality or photo quality for any requested attribute.'
    return runtime

def checks(runtime, cases: list[dict]) -> dict:
    """Check quoted and contextual polarity; emit only document-level candidates."""
    import pandas as pd
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    runtime.legacy.guard(1.8)
    model = AutoModelForSequenceClassification.from_pretrained(runtime.legacy.OLD / 'models/nli', local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32).eval().to('cuda')
    tokenizer = AutoTokenizer.from_pretrained(runtime.legacy.OLD / 'models/nli', local_files_only=True, use_fast=False)
    assert all((p.device.type == 'cuda' for p in model.parameters()))
    names = {int(k): v.lower() for (k, v) in model.config.id2label.items()}
    assert 'entailment' in names.values()
    rows = []
    pair_count = 0
    for case in cases:
        extraction = json.loads((ROOT / 'restricted/extract' / (case['case_id'] + '.json')).read_text(encoding='utf-8'))
        assert extraction['input_sha256'] == runtime.fingerprint(dict(case=case, prompt=runtime.PROMPT))
        parsed = extraction.get('parsed', {})
        for (index, opinion) in enumerate(parsed.get('opinions', [])):
            context = runtime.context_window(case['text'], opinion['quote'])
            requests = []
            target = SPEC[case['topic']][2]
            for premise in [context, opinion['quote']]:
                requests.extend([(premise, f'The writer evaluates {target}.'), (premise, f'The writer expresses a favorable opinion about {target}.'), (premise, f'The writer expresses an unfavorable opinion about {target}.')])
            scores = []
            for (premise, hypothesis) in requests:
                length = len(tokenizer(premise, hypothesis)['input_ids'])
                inputs = tokenizer(premise, hypothesis, padding=True, max_length=512, truncation='only_first', return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    probabilities = model(**inputs).logits.float().softmax(-1)[0].cpu().tolist()
                scores.append(dict(scores={names[i]: x for (i, x) in enumerate(probabilities)}, truncated=length > 512))
                pair_count += 1
            clabel = signed_label(*[x['scores']['entailment'] for x in scores[:3]], any((x['truncated'] for x in scores[:3])))
            qlabel = signed_label(*[x['scores']['entailment'] for x in scores[3:]], any((x['truncated'] for x in scores[3:])))
            guard = attribute_guard(case['topic'], opinion['quote'] + ' ' + opinion['target_quote'])
            valid = bool(opinion['quote_valid'] and opinion['target_quote_valid'] and (parsed.get('status') == 'evaluative') and (parsed.get('setting') in {'public_outdoor', 'shared_outdoor'}) and guard)
            candidate = valid and clabel == qlabel == opinion['polarity'] and (opinion['polarity'] in {'positive', 'negative'})
            row = dict(case_id=case['case_id'], document_id=case['document_id'], facet=case['topic'], name=case['name'], platform=case['platform'], origin=case['origin'], image_present=bool(case.get('image_path')), quote=opinion['quote'], target_quote=opinion['target_quote'], object=parsed.get('object'), polarity=opinion['polarity'], quote_valid=opinion['quote_valid'], target_quote_valid=opinion['target_quote_valid'], attribute_guard=guard, context_label=clabel, quote_label=qlabel, machine_candidate=candidate, numeric_valence_code=(1 if opinion['polarity'] == 'positive' else -1) if candidate else None, calibrated_intensity=False, human_validated=False, year=case.get('year'), tract_geoid_native=case.get('tract_geoid_native'), boundary_vintage=case.get('boundary_vintage'))
            rows.append(row)
            save(ROOT / 'restricted/nli' / (case['case_id'] + '_' + str(index) + '.json'), dict(records=scores, device='cuda', calibrated=False))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    columns = ['case_id', 'document_id', 'facet', 'name', 'platform', 'origin', 'image_present', 'quote', 'target_quote', 'object', 'polarity', 'quote_valid', 'target_quote_valid', 'attribute_guard', 'context_label', 'quote_label', 'machine_candidate', 'numeric_valence_code', 'calibrated_intensity', 'human_validated', 'year', 'tract_geoid_native', 'boundary_vintage']
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(ROOT / 'restricted/OPINION_LEDGER.csv', index=False, encoding='utf-8-sig')
    selected = frame[frame.machine_candidate.eq(True)].drop_duplicates(['origin', 'document_id', 'facet', 'polarity'])
    selected.to_csv(ROOT / 'restricted/DOCUMENT_VALENCE_CANDIDATES.csv', index=False, encoding='utf-8-sig')
    result = dict(conditions=len(cases), documents=len({c['document_id'] for c in cases}), opinions=len(frame), nli_pairs=pair_count, parse_failures=sum((json.loads((ROOT / 'restricted/extract' / (c['case_id'] + '.json')).read_text(encoding='utf-8'))['parse_status'] != 'parsed' for c in cases)), invalid_quotes=int((~frame.quote_valid.astype(bool)).sum()), invalid_target_quotes=int((~frame.target_quote_valid.astype(bool)).sum()), candidate_units=len(selected), candidate_documents=int(selected.document_id.nunique()), candidate_positive=int(selected.polarity.eq('positive').sum()), candidate_negative=int(selected.polarity.eq('negative').sum()), origins=dict(Counter(selected.origin)), facets=dict(Counter(selected.facet)), video_tracts_assigned=0, validated_routes=0, final_tract_s_computed=False, divergence_computed=False, human_labels=0, health_training=False, proxy_analysis=True, formal=False)
    save(ROOT / 'RESULTS.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result

def physical() -> None:
    """Produce one QA-masked physical candidate per theme, never a composite."""
    import numpy as np
    import pandas as pd
    columns = list(dict.fromkeys(KEYS + [s[4] for s in SPECS] + [s[5] for s in SPECS if s[5]] + ['city_clipped_city_area_overlap_share', 'gsv_temporal_proxy_share', 'gsv_future_source_share']))
    frame = pd.read_parquet(PHYSICAL, columns=columns)
    assert len(frame) == 8440 and (not frame.duplicated(KEYS).any())
    scope = frame.city_clipped_city_area_overlap_share.ge(0.01)
    assert int(scope.sum()) == 7982
    output = frame[KEYS].copy()
    output['in_existing_city_scope'] = scope
    output['gsv_temporal_proxy_share'] = frame.gsv_temporal_proxy_share
    output['gsv_future_source_share'] = frame.gsv_future_source_share
    summaries = []
    for (key, name, target, words, field, mask, direction, caveat) in SPECS:
        values = pd.to_numeric(frame[field], errors='raise')
        supported = np.isfinite(values)
        if mask:
            assert set(frame[mask].dropna().unique()).issubset({True, False, 0, 1})
            supported &= frame[mask].astype('boolean').fillna(False).astype(bool)
        supported &= scope
        output[key + '_raw'] = values.where(supported)
        output[key + '_supported'] = supported
        signed = values * direction
        output[key + '_relative_favourability'] = signed.where(supported).rank(method='average', pct=True) if direction else np.nan
        summaries.append(dict(facet=key, name=name, field=field, qa_mask=mask, direction=direction, denominator=int(scope.sum()), physical_supported=int(supported.sum()), missing_pct=100 * (1 - supported[scope].mean()), eligible_directional_values=int(output[key + '_relative_favourability'].notna().sum()), note=caveat, new_valence_validated=False, common_unit_validated=False))
    output.to_parquet(ROOT / 'SINGLE_ATTRIBUTE_PHYSICAL_CANDIDATE.parquet', index=False)
    pd.DataFrame(summaries).to_csv(ROOT / 'SINGLE_ATTRIBUTE_MEASUREMENT_TABLE.csv', index=False, encoding='utf-8-sig')
    save(ROOT / 'physical_execution.json', dict(rows=len(frame), city_rows=int(scope.sum()), physical_sha256=digest(PHYSICAL), fields_loaded=columns, reference='pooled descriptive 2014-2023 existing city keys; refit train-only for predictive use', no_composite=True, no_imputation=True, no_health_outcomes_loaded=True, divergence_computed=False, proxy_analysis=True, formal=False))

def main() -> None:
    """Execute bounded stages with unique lock, frozen contract and checkpoints."""
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'physical', 'extract', 'checks', 'gpu'])
    args = parser.parse_args()
    if args.stage in {'prepare', 'physical'}:
        {'prepare': prepare, 'physical': physical}[args.stage]()
        return
    import psutil
    import torch
    import transformers
    lock = ROOT / 'inference.lock.json'
    with lock.open('x', encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(), create_time=psutil.Process().create_time(), stage=args.stage), stream)
    try:
        torch.set_num_threads(2)
        torch.manual_seed(20261019)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; no CPU fallback')
        contract = dict(code_sha256=digest(Path(__file__)), runtime_sha256=digest(RUNTIME), cases_sha256=digest(ROOT / 'restricted/cases.jsonl'), protocol_sha256=digest(ROOT / 'PROTOCOL_CN.md'), seed=20261019)
        path = ROOT / 'frozen_contract.json'
        if path.exists():
            assert json.loads(path.read_text(encoding='utf-8')) == contract, 'Frozen contract changed'
        else:
            save(path, contract)
        runtime = load_runtime()
        cases = read_cases(ROOT / 'restricted/cases.jsonl')
        for stage in ['extract', 'checks'] if args.stage == 'gpu' else [args.stage]:
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            result = runtime.extract(cases) if stage == 'extract' else checks(runtime, cases)
            gc.collect()
            torch.cuda.empty_cache()
            result.update(stage=stage, pid=os.getpid(), seconds=time.perf_counter() - start, device='cuda', gpu=torch.cuda.get_device_name(), peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024 ** 3, torch=torch.__version__, transformers=transformers.__version__, cpu_offload=False, **contract)
            save(ROOT / (stage + '_execution.json'), result)
            print(json.dumps(dict(stage=stage, complete=True, seconds=result['seconds'])), flush=True)
    finally:
        lock.unlink()
if __name__ == '__main__':
    main()
