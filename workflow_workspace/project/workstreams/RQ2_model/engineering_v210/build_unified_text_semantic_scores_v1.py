"""Build a unified, outcome-blind semantic text proxy for D1--D10.

The script reuses the already independently verified Google and Flickr
SigLIP2 text embeddings.  It encodes a frozen positive/negative prompt pair
per dimension, computes a contrastive score (negative similarity minus
positive similarity), and aggregates source channels with equal source/year
weight.  No health outcome is read and no missing value is filled.
"""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[4]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'google/siglip2-base-patch16-224'
MODEL_REVISION = '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'
OUT = ROOT / 'runs' / 'v210_unified_text_semantic_proxy_r1'
TMP = ROOT / 'tmp' / 'v210_unified_text_semantic_proxy_r1'
CORE = ROOT / 'tmp' / 'numeric_input_v208_proxy_gsv_os' / 'core_inputs.npz'
GOOGLE_INDEX = ROOT / 'tmp' / 'google_text_embedding_v203' / 'tract_year_index.parquet'
GOOGLE_VECTORS = ROOT / 'tmp' / 'google_text_embedding_v203' / 'tract_year_embeddings.npy'
FLICKR_INDEX = ROOT / 'tmp' / 'flickr_text_embedding_v195' / 'tract_year_index.parquet'
FLICKR_VECTORS = ROOT / 'tmp' / 'flickr_text_embedding_v195' / 'tract_year_embeddings.npy'
PROMPTS = {'D1': ('a place with little greenery or water, barren and gray', 'a pleasant green and blue natural environment with trees, parks, and water'), 'D2': ('a crowded, enclosed, heavily built urban environment', 'an open, uncrowded, spacious urban environment'), 'D3': ('a place that is difficult, unsafe, or uncomfortable to walk in', 'a place that is easy, safe, and comfortable to walk in'), 'D4': ('an unsafe, disorderly, threatening public place', 'a safe, orderly, reassuring public place'), 'D5': ('a dirty, littered, poorly maintained public place', 'a clean and well maintained public place'), 'D6': ('a dull, inactive place with few opportunities for activity', 'a lively, active place with many opportunities for activity'), 'D7': ('a very hot, stuffy, heat-stressed outdoor environment', 'a cool, comfortable outdoor environment without heat stress'), 'D8': ('a polluted outdoor environment with smog, fumes, or poor air quality', 'an outdoor environment with clean, fresh air'), 'D9': ('a loud, noisy environment with disturbing sound', 'a quiet environment with little disturbing sound'), 'D10': ('a congested, stressful traffic environment with difficult travel', 'a smooth, uncongested traffic environment with easy travel')}
OBJECTIVE = {'D1': [('d1_obj_natural_green_fraction', -1), ('d1_obj_tree_canopy_mean_pct', -1), ('d1_obj_water_fraction', -1)], 'D2': [('d2_obj_housing_density_per_km2', 1), ('d2_obj_impervious_mean_pct', 1), ('d2_obj_population_density_per_km2', 1)], 'D3': [('d3_obj_intersection_density_per_km2', -1), ('d3_obj_largest_component_node_share', -1), ('d3_obj_walkable_edge_density_km_per_km2', -1)], 'D4': [('d4_admin_all_reported_records_per_km2', 1), ('d4_admin_interpersonal_reported_records_per_km2', 1)], 'D5': [('d5_admin_311_litter_event_density_per_km2', 1), ('d5_admin_median_close_days', 1)], 'D6': [('d6_obj_opportunity_density_per_km2', -1), ('d6_obj_opportunity_group_shannon', -1)], 'D7': [('d7_obj_lst_summer_mean_c', 1), ('d7_obj_lst_summer_p90_c', 1)], 'D8': [('d8_obj_no2_idw_concentration', 1), ('d8_obj_o3_idw_concentration', 1), ('d8_obj_pm25_idw_concentration', 1)], 'D9': [('d9_obj_conditional_mean_dba', 1), ('d9_obj_share_ge55_dba', 1)], 'D10': [('d10_obj_directional_vmt_per_day', 1), ('d10_obj_region_inverse_speed', 1), ('d10_obj_segment_inverse_speed', 1)]}

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda : f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()

def encode_prompts() -> np.ndarray:
    """Encode frozen prompt strings with the same offline SigLIP2 text head."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True, use_safetensors=True, dtype=torch.float32).eval().to('cuda' if torch.cuda.is_available() else 'cpu')
    device = next(model.parameters()).device
    texts = [p for dim in PROMPTS for p in PROMPTS[dim]]
    tokens = tokenizer(texts, padding=True, return_tensors='pt')
    attention_mask = tokens['input_ids'].ne(tokenizer.pad_token_id).long()
    with torch.inference_mode():
        z = model.get_text_features(input_ids=tokens['input_ids'].to(device), attention_mask=attention_mask.to(device)).float()
        z = torch.nn.functional.normalize(z, dim=-1).cpu().numpy().astype(np.float32)
    del model
    if not np.isfinite(z).all() or z.shape != (20, 768):
        raise ValueError(f'Unexpected prompt embedding shape/values: {z.shape}')
    return z

def contrastive(vectors: np.ndarray, prompts: np.ndarray) -> np.ndarray:
    """Return 10 adverse-oriented scores for normalized text vectors."""
    score = vectors @ prompts.T
    out = np.empty((vectors.shape[0], len(PROMPTS)), dtype=np.float32)
    for j in range(len(PROMPTS)):
        out[:, j] = score[:, 2 * j] - score[:, 2 * j + 1]
    return out

def yearly_z(value: pd.Series, year: pd.Series) -> pd.Series:
    """Within-year z-score; one-observation years remain unavailable."""
    grouped = value.groupby(year, sort=False)
    mean = grouped.transform('mean')
    sd = grouped.transform(lambda x: x.std(ddof=0))
    return (value - mean).where(sd > 1e-12) / sd.where(sd > 1e-12)

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    for p in [CORE, GOOGLE_INDEX, GOOGLE_VECTORS, FLICKR_INDEX, FLICKR_VECTORS]:
        if not p.exists():
            raise FileNotFoundError(p)
    core = np.load(CORE, allow_pickle=False)
    keys = pd.DataFrame({'tract_geoid_native': core['ids'].astype(str), 'health_reference_year': core['years'].astype(int), 'boundary_vintage': core['vintages'].astype(int)})
    features = [str(x) for x in core['features'].tolist()]
    current = pd.DataFrame(core['current'], columns=features)
    available = pd.DataFrame(core['current_available'], columns=features)
    prompts = encode_prompts()
    np.save(TMP / 'prompt_embeddings.npy', prompts, allow_pickle=False)
    g_idx = pd.read_parquet(GOOGLE_INDEX).copy()
    g_vec = np.load(GOOGLE_VECTORS, mmap_mode='r')
    if len(g_idx) != g_vec.shape[0] or not g_idx['available'].all():
        raise ValueError('Google index/vector invariant failed')
    g_scores = contrastive(np.asarray(g_vec, dtype=np.float32), prompts)
    g = g_idx[['tract_geoid_native', 'health_reference_year', 'boundary_vintage', 'reviews', 'available']].copy()
    g['source'] = 'google_text'
    f_idx = pd.read_parquet(FLICKR_INDEX).copy()
    f_vec = np.load(FLICKR_VECTORS, mmap_mode='r')
    if len(f_idx) != f_vec.shape[0] or not f_idx['available'].all():
        raise ValueError('Flickr index/vector invariant failed')
    f_scores = contrastive(np.asarray(f_vec, dtype=np.float32), prompts)
    f = f_idx[['tract_geoid_native', 'health_reference_year', 'boundary_vintage', 'channel', 'text_records', 'available']].copy()
    f = f.rename(columns={'text_records': 'reviews'})
    f['source'] = f['channel'].astype(str)
    f.drop(columns=['channel'], inplace=True)
    rows = []
    for (table, score) in [(g, g_scores), (f, f_scores)]:
        z = pd.DataFrame(score, columns=[f'raw_{d}' for d in PROMPTS])
        part = pd.concat([table.reset_index(drop=True), z], axis=1)
        for dim in PROMPTS:
            part[f'z_{dim}'] = yearly_z(part[f'raw_{dim}'], part['health_reference_year'])
        rows.append(part)
    src = pd.concat(rows, ignore_index=True)
    out = keys.copy()
    for dim in PROMPTS:
        vals = src.pivot_table(index=['tract_geoid_native', 'health_reference_year', 'boundary_vintage'], columns='source', values=f'z_{dim}', aggfunc='mean')
        n_sources = vals.notna().sum(axis=1)
        vals['s_unified'] = vals.mean(axis=1, skipna=True)
        vals['n_sources'] = n_sources
        vals = vals[['s_unified', 'n_sources']].reset_index()
        vals = vals.rename(columns={'s_unified': f's_{dim.lower()}_semantic_z', 'n_sources': f's_{dim.lower()}_n_sources'})
        out = out.merge(vals, on=['tract_geoid_native', 'health_reference_year', 'boundary_vintage'], how='left')
    for (dim, cols) in OBJECTIVE.items():
        obj_parts = []
        for (col, sign) in cols:
            if col not in current:
                raise KeyError(col)
            x = current[col].where(available[col].astype(bool)).astype(float) * sign
            obj_parts.append(yearly_z(x, keys['health_reference_year']))
        obj = pd.concat(obj_parts, axis=1).mean(axis=1, skipna=True)
        s = out[f's_{dim.lower()}_semantic_z']
        out[f'o_{dim.lower()}_composite_z'] = obj
        out[f'delta_{dim.lower()}_signed_s_minus_o'] = s - obj
        out[f'delta_{dim.lower()}_absolute'] = (s - obj).abs()
    support = src.groupby(['tract_geoid_native', 'health_reference_year', 'boundary_vintage'], as_index=False).agg(text_sources=('source', 'nunique'), text_review_records=('reviews', 'sum'))
    out = out.merge(support, on=['tract_geoid_native', 'health_reference_year', 'boundary_vintage'], how='left')
    out = out.sort_values(['tract_geoid_native', 'health_reference_year', 'boundary_vintage']).reset_index(drop=True)
    out_path = TMP / 'unified_text_semantic_scores_and_deviations.parquet'
    out.to_parquet(out_path, index=False)
    manifest = {'status': 'PROVISIONAL_SEMANTIC_TEXT_PROXY', 'generated_at_utc': stamp(), 'rows': int(len(out)), 'dimensions': list(PROMPTS), 'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'prompt_sha256': sha(TMP / 'prompt_embeddings.npy'), 'source_sha256': {'core_inputs': sha(CORE), 'google_index': sha(GOOGLE_INDEX), 'google_vectors': sha(GOOGLE_VECTORS), 'flickr_index': sha(FLICKR_INDEX), 'flickr_vectors': sha(FLICKR_VECTORS)}, 'health_outcome_read': False, 'health_training_steps': 0, 'formal': False, 'proxy_analysis': True, 'missing_values': 'preserved_as_NA_with_explicit_source_support; no_zero_fill_no_interpolation', 'score_orientation': 'larger_values_mean_more_adverse_expressed_environment', 'aggregation': 'within_year_source_z_then_equal_available_source_mean', 'note': 'Candidate semantic scores require outcome-blind manual/construct validation before any model retraining.', 'output_sha256': sha(out_path)}
    (OUT / 'completion.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
