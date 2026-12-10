"""Prepare outcome-blind objective recovery masks; no imputation or model fitting."""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(_release_path('PROJECT_ROOT', '.'))
OUT = Path(_release_path('STUDY_WORKSPACE', 'journal_quality_revision_20261124/environment_extension'))
RQ1 = ROOT / 'workstreams/RQ1_measurement'
BASE = ROOT / 'MM-GTGNNWR/outputs/processed/tract_year_mvp.csv'
ROW_KEYS = ROOT / 'workstreams/RQ2_model/tmp/numeric_input_v208_proxy_gsv_os/core_inputs.npz'
SUPPORT = OUT / 'Native_Row_Support.csv'
SEM_DIR = Path(_release_path('STUDY_WORKSPACE', 'measurement_full_coverage_20261121/recovered'))

def norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'tract_id' in df.columns and 'tract_geoid_native' not in df.columns:
        df = df.rename(columns={'tract_id': 'tract_geoid_native'})
    if 'health_year' in df.columns and 'health_reference_year' not in df.columns:
        df = df.rename(columns={'health_year': 'health_reference_year'})
    df['tract_geoid_native'] = df['tract_geoid_native'].astype('string').str.replace('\\.0$', '', regex=True).str.zfill(11)
    df['health_reference_year'] = pd.to_numeric(df['health_reference_year'], errors='coerce').astype('Int64')
    return df

def finite(df, col):
    return pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan).notna()

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda : f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    keys = ['tract_geoid_native', 'health_reference_year']
    with np.load(ROW_KEYS, allow_pickle=False) as a:
        base = pd.DataFrame({'tract_geoid_native': a['ids'].astype(str), 'health_reference_year': a['years'].astype(int)})
    if len(base) != 8440:
        raise RuntimeError(f'unexpected_native_rows={len(base)}')
    base['numeric_row'] = np.arange(len(base), dtype=int)
    out = base.copy()
    d7 = norm(pd.read_csv(RQ1 / 'D7_LANDSAT_LST_TRACT_YEAR_COMPONENTS_V2.csv', low_memory=False))
    d7 = d7[keys + [c for c in ['d7_selected_scene_count', 'd7_valid_scene_count', 'd7_valid_pixel_observations', 'd7_valid_observation_fraction', 'engineering_eligible', 'd7_lst_summer_mean_c', 'd7_lst_summer_p90_c'] if c in d7.columns]].drop_duplicates(keys)
    for c in ['d7_selected_scene_count', 'd7_valid_scene_count', 'd7_valid_pixel_observations', 'd7_valid_observation_fraction', 'engineering_eligible', 'd7_lst_summer_mean_c', 'd7_lst_summer_p90_c']:
        if c in d7:
            d7[c] = pd.to_numeric(d7[c], errors='coerce')
    d7['d7_s3_main'] = (d7.get('d7_valid_scene_count', 0) >= 3) & (d7.get('d7_valid_pixel_observations', 0) >= 100) & (d7.get('d7_valid_observation_fraction', 0) >= 0.5) & finite(d7, 'd7_lst_summer_mean_c')
    d7['d7_s2_moderate'] = (d7.get('d7_valid_scene_count', 0) >= 2) & (d7.get('d7_valid_pixel_observations', 0) >= 50) & (d7.get('d7_valid_observation_fraction', 0) >= 0.3) & finite(d7, 'd7_lst_summer_mean_c')
    d7['d7_s1_low'] = (d7.get('d7_valid_scene_count', 0) >= 1) & (d7.get('d7_valid_pixel_observations', 0) >= 25) & (d7.get('d7_valid_observation_fraction', 0) >= 0.2) & finite(d7, 'd7_lst_summer_mean_c')
    d7['d7_finite'] = finite(d7, 'd7_lst_summer_mean_c')
    out = out.merge(d7[keys + [c for c in d7.columns if c.startswith('d7_')]], on=keys, how='left', validate='one_to_one')

    def add_d10(filename, value_col, prefix):
        nonlocal out
        p = RQ1 / filename
        z = norm(pd.read_csv(p, low_memory=False))
        cols = [c for c in ['engineering_eligible', 'source_download_complete', 'city_valid_days', 'segment_count_eligible', value_col, 'year'] if c in z.columns]
        z = z[keys + cols].drop_duplicates(keys)
        for c in cols:
            z[c] = pd.to_numeric(z[c], errors='coerce')
        val = f'{prefix}_finite'
        main = f'{prefix}_main'
        z[val] = finite(z, value_col)
        if 'engineering_eligible' in z:
            z[main] = z['engineering_eligible'].eq(1) & z[val]
        else:
            z[main] = z[val]
        keep = keys + [val, main]
        out = out.merge(z[keep], on=keys, how='left', validate='one_to_one')
    add_d10('D10_REGION_CONGESTION_TRACT_YEAR_COMPONENTS_V2.csv', 'd10_region_inverse_speed', 'd10_region')
    add_d10('D10_SEGMENT_SPEED_TRACT_YEAR_V4.csv', 'd10_segment_inverse_speed_eligible', 'd10_segment')
    add_d10('D10_SEGMENT_ADT_VMT_TRACT_YEAR_V4.csv', 'd10_directional_vmt_per_day_eligible', 'd10_vmt')
    support = pd.read_csv(SUPPORT)
    if len(support) != len(out) or not np.array_equal(support['numeric_row'].to_numpy(), np.arange(len(out))):
        raise RuntimeError('support_rows_not_native_indexed_8440')
    s_d7 = np.zeros(len(out), dtype=bool)
    s_d10 = np.zeros(len(out), dtype=bool)
    for case_dir in sorted(SEM_DIR.glob('C*')):
        p = case_dir / 'SEMANTIC_MEASUREMENT.npz'
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as a:
            n = int(a['fit_n'])
            ids = a['ids'][n:].astype(int)
            s = a['within_year_TRAIN'][n:]
            s_d7[ids] |= np.isfinite(s[:, 6])
            s_d10[ids] |= np.isfinite(s[:, 9])
    out['subjective_core6'] = support['core6'].astype(bool).to_numpy()
    out['subjective_D7'] = s_d7
    out['subjective_D10'] = s_d10
    assert np.array_equal(out.health_reference_year.to_numpy(int), support.year.to_numpy(int))
    out['D7_S3_pair'] = out.get('subjective_core6', False) & out.get('subjective_D7', False) & out['d7_s3_main'].fillna(False)
    out['D7_S2_pair'] = out.get('subjective_core6', False) & out.get('subjective_D7', False) & out['d7_s2_moderate'].fillna(False)
    out['D7_S1_pair'] = out.get('subjective_core6', False) & out.get('subjective_D7', False) & out['d7_s1_low'].fillna(False)
    d10_main = out[['d10_region_main', 'd10_segment_main', 'd10_vmt_main']].fillna(False).any(axis=1)
    d10_fin = out[['d10_region_finite', 'd10_segment_finite', 'd10_vmt_finite']].fillna(False).any(axis=1)
    out['d10_main_any'] = d10_main
    out['d10_finite_any'] = d10_fin
    out['D10_REGION_pair'] = out.get('subjective_core6', False) & out.get('subjective_D10', False) & out['d10_region_main'].fillna(False)
    out['D10_ANY_FINITE_pair'] = out.get('subjective_core6', False) & out.get('subjective_D10', False) & d10_fin
    out['D7_S2_D10_REGION_pair'] = out.get('subjective_core6', False) & out.get('subjective_D7', False) & out.get('subjective_D10', False) & out['d7_s2_moderate'].fillna(False) & out['d10_region_main'].fillna(False)
    out = out.sort_values(keys).reset_index(drop=True)
    out.to_csv(OUT / 'OBJECTIVE_RECOVERY_CANDIDATES_V1.csv', index=False, lineterminator='\n')
    cand = ['D7_S3_pair', 'D7_S2_pair', 'D7_S1_pair', 'D10_REGION_pair', 'D10_ANY_FINITE_pair', 'D7_S2_D10_REGION_pair']
    rows = []
    for c in cand:
        by = out.assign(year=out.health_reference_year).groupby('year')[c].agg(['sum', 'count', 'mean']).reset_index()
        rows.append({'candidate': c, 'native_rows': len(out), 'paired_rows': int(out[c].sum()), 'coverage': float(out[c].mean()), 'worst_year_coverage': float(by['mean'].min()), 'years': int(by.shape[0])})
        by.to_csv(OUT / f'{c}_BY_YEAR.csv', index=False)
    summary = {'status': 'prepared_outcome_blind_no_imputation', 'native_rows': len(out), 'candidates': rows, 'source_sha256': {str(p): sha(p) for p in [BASE, SUPPORT, RQ1 / 'D7_LANDSAT_LST_TRACT_YEAR_COMPONENTS_V2.csv', RQ1 / 'D10_REGION_CONGESTION_TRACT_YEAR_COMPONENTS_V2.csv', RQ1 / 'D10_SEGMENT_SPEED_TRACT_YEAR_V4.csv', RQ1 / 'D10_SEGMENT_ADT_VMT_TRACT_YEAR_V4.csv']}, 'code_sha256': sha(Path(__file__))}
    (OUT / 'OBJECTIVE_RECOVERY_CANDIDATES_V1.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
