"""Recover the 2018 source transition and map regional probes to native tracts.

Old and new API time windows do not overlap. Regional speed is a coarse probe
proxy; this process does not turn it into street-level traffic exposure.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
import requests
import geopandas as gpd
from recover_official_sanitation import geometry, KEYS
R = Path(__file__).resolve().parent
OLD = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ1_measurement/D10_REGION_CONGESTION_TRACT_YEAR_COMPONENTS_V2.csv'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
WINDOWS = [('legacy', 'emtn-qqdi', '2018-01-01T00:00:00', '2018-03-09T00:00:00', 'number_of_reads'), ('modern', 'kf7e-cur8', '2018-03-09T00:00:00', '2019-01-01T00:00:00', 'num_reads')]

def get(ds, query, name):
    folder = R / 'traffic_raw'
    folder.mkdir(exist_ok=True)
    p = folder / (name + '.json')
    if p.exists():
        return json.loads(p.read_bytes())['rows']
    response = requests.get(f'https://data.cityofchicago.org/resource/{ds}.json', params=query, timeout=(10, 90))
    response.raise_for_status()
    rows = response.json()
    p.write_text(json.dumps(dict(url=response.url, query=query, retrieved_UTC=datetime.now(timezone.utc).isoformat(), rows=rows), indent=2), encoding='utf8')
    return rows

def daily(window):
    (label, ds, start, end, reads) = window
    cached = R / 'traffic_raw' / (label + '_daily_2018.json')
    if cached.exists():
        a = pd.DataFrame(json.loads(cached.read_bytes())['rows'])
    else:
        cuts = [pd.Timestamp(start)]
        cuts.extend((x for x in pd.date_range('2018-01-01', '2019-01-01', freq='MS') if pd.Timestamp(start) < x < pd.Timestamp(end)))
        cuts.append(pd.Timestamp(end))
        parts = []
        for (first, last) in zip(cuts[:-1], cuts[1:]):
            q = {'$select': f'region_id,date_trunc_ymd(time) as day,count(*) as n_obs,count(distinct time) as n_times,sum(speed) as sum_speed,avg(bus_count) as mean_bus_count,sum({reads}) as reads,min(time) as first,max(time) as last', '$where': f"time >= '{first.isoformat()}' AND time < '{last.isoformat()}' AND speed >= 0", '$group': 'region_id,day', '$order': 'region_id,day', '$limit': 50000}
            parts.append(pd.DataFrame(get(ds, q, label + '_daily_' + first.strftime('%Y%m%d'))))
            print(json.dumps(dict(source=label, month=str(first.date()), aggregated_rows=len(parts[-1]))), flush=True)
        a = pd.concat(parts, ignore_index=True)
    assert len(a) < 50000 and (not a.empty)
    for c in ['region_id', 'n_obs', 'n_times', 'sum_speed', 'mean_bus_count', 'reads']:
        a[c] = pd.to_numeric(a[c], errors='raise')
    a['source'] = label
    a['dataset'] = ds
    a['day'] = pd.to_datetime(a.day)
    assert a.day.ge(pd.Timestamp(start)).all() and a.day.lt(pd.Timestamp(end)).all()
    return a

def main():
    protocol = dict(question='Can complete calendar2018 regional speed observations be recovered across the official source transition?', windows=[dict(source=x[0], dataset=x[1], start_inclusive=x[2], end_exclusive=x[3]) for x in WINDOWS], rationale='Legacy archive has Jan-Feb2018; modern archive begins09Mar2018. Cut at09Mar00:00, retain within-day gap and report it.', primary_2018_support='At least300 distinct observed days, all12 calendar months, finite positive weighted mean speed per region', aggregation='Sum of source-day speed sums divided by observation counts, with source-era and duplicate-timestamp diagnostics', spatial='Actual frozen numeric ids/years/vintages; centroid in projected native-boundary geometry assigned only to one official region rectangle', source_2018_bounds='Require constant north/south/east/west per region in modern2018 source', other_years='Retain existing regional annual component values; reassign only geographic support to actual native boundary centroids', health_targets_read=False, neural_training=0, original_B2_changed=False, formal=False, proxy_analysis=True)
    (R / 'TRAFFIC_RECOVERY_PROTOCOL.json').write_text(json.dumps(protocol, indent=2), encoding='utf8')
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pd.concat(list(pool.map(daily, WINDOWS)), ignore_index=True)
    assert not a[['region_id', 'day']].duplicated().any(), 'Overlapping source windows'
    a['month'] = a.day.dt.month
    grouped = a.groupby('region_id').agg(n_obs=('n_obs', 'sum'), sum_speed=('sum_speed', 'sum'), observed_days=('day', 'nunique'), observed_months=('month', 'nunique'), GPS_reads=('reads', 'sum'), distinct_timestamps=('n_times', 'sum'))
    grouped['mean_speed_mph'] = grouped.sum_speed / grouped.n_obs
    grouped['engineering_eligible'] = grouped.observed_days.ge(300) & grouped.observed_months.eq(12) & grouped.mean_speed_mph.gt(0)
    grouped['inverse_speed'] = 1 / grouped.mean_speed_mph
    grouped = grouped.reset_index()
    assert len(grouped) == 29
    a.to_csv(R / 'TRAFFIC_2018_REGION_DAY.csv', index=False)
    grouped.to_csv(R / 'TRAFFIC_2018_REGION_ANNUAL.csv', index=False)
    bquery = {'$select': 'region_id,min(north) as north_min,max(north) as north_max,min(south) as south_min,max(south) as south_max,min(east) as east_min,max(east) as east_max,min(west) as west_min,max(west) as west_max', '$where': "time >= '2018-03-09T00:00:00' AND time < '2019-01-01T00:00:00'", '$group': 'region_id', '$limit': 100}
    bounds = pd.DataFrame(get('kf7e-cur8', bquery, 'bounds_2018')).apply(pd.to_numeric)
    for c in ['north', 'south', 'east', 'west']:
        assert np.array_equal(bounds[c + '_max'], bounds[c + '_min'])
        bounds[c] = bounds[c + '_max']
    assert len(bounds) == 29 and (not bounds.region_id.duplicated().any())
    old = pd.read_csv(OLD, dtype={'tract_geoid_native': str})
    with np.load(KEYS, allow_pickle=False) as z:
        native = pd.DataFrame(dict(numeric_row=np.arange(len(z['ids'])), tract_id=z['ids'].astype(str), year=z['years'].astype(int), vintage=z['vintages'].astype(int)))
    xy = {}
    pins = []
    for (vintage, support) in [(2010, 2019), (2020, 2022)]:
        (geo, pin) = geometry(support)
        pins.append(pin)
        projected = geo.to_crs(32616)
        centres = gpd.GeoDataFrame(projected[['tract_id']].copy(), geometry=projected.geometry.centroid, crs=projected.crs)
        centres = centres.to_crs(4326)
        xy[vintage] = {r.tract_id: (r.geometry.x, r.geometry.y) for r in centres.itertuples()}
    regions = []
    for row in native.itertuples():
        (lon, lat) = xy[row.vintage][row.tract_id]
        hit = bounds[(bounds.south <= lat) & (bounds.north >= lat) & (bounds.west <= lon) & (bounds.east >= lon)]
        assert len(hit) <= 1
        regions.append(float(hit.iloc[0].region_id) if len(hit) == 1 else np.nan)
    native['region_id'] = regions
    all_annual = []
    for year in range(2014, 2024):
        if year == 2018:
            q = grouped[['region_id', 'mean_speed_mph', 'inverse_speed', 'engineering_eligible']].copy()
            q['source_era'] = 'legacy_to_modern_nonoverlap'
            q['year'] = year
        else:
            raw = old[old.health_reference_year.eq(year) & old.region_id.notna()]
            verify = raw.groupby('region_id').d10_region_mean_speed_mph.nunique(dropna=False)
            assert verify.max() == 1
            q = raw.drop_duplicates('region_id')[['region_id', 'd10_region_mean_speed_mph', 'd10_region_inverse_speed']].rename(columns={'d10_region_mean_speed_mph': 'mean_speed_mph', 'd10_region_inverse_speed': 'inverse_speed'})
            q['engineering_eligible'] = q.mean_speed_mph.gt(0) & np.isfinite(q.inverse_speed)
            q['source_era'] = 'legacy' if year <= 2017 else 'modern'
            q['year'] = year
        all_annual.append(q)
    native = native.merge(pd.concat(all_annual, ignore_index=True), on=['year', 'region_id'], how='left', validate='many_to_one').sort_values('numeric_row')
    native['engineering_eligible'] = native.engineering_eligible.fillna(False).astype(bool)
    native['source_spatial_support'] = 'coarse29region_probe_speed'
    native['formal_score_eligible'] = False
    assert len(native) == 8440 and np.array_equal(native.numeric_row, np.arange(8440))
    old_compare = old.rename(columns={'tract_geoid_native': 'tract_id', 'health_reference_year': 'year'})[['tract_id', 'year', 'region_id', 'engineering_eligible']]
    matched = native[['tract_id', 'year', 'region_id', 'engineering_eligible']].merge(old_compare, on=['tract_id', 'year'], how='left', suffixes=['_native', '_old'], validate='one_to_one')
    changed = matched.region_id_native.fillna(-1).ne(matched.region_id_old.fillna(-1))
    native.to_csv(R / 'TRAFFIC_REGION_NATIVE_TRACT_YEAR.csv', index=False)
    byyear = native.groupby('year').agg(native_rows=('numeric_row', 'size'), available=('engineering_eligible', 'sum'))
    byyear.to_csv(R / 'TRAFFIC_NATIVE_COVERAGE_BY_YEAR.csv')
    receipt = dict(status='calendar2018_recovered_and_native_region_alignment_prepared', regions2018=29, eligible_regions2018=int(grouped.engineering_eligible.sum()), minimum_observed_days=int(grouped.observed_days.min()), maximum_observed_days=int(grouped.observed_days.max()), calendar_months_minimum=int(grouped.observed_months.min()), source_region_days=len(a), source_observations=int(a.n_obs.sum()), duplicate_timestamp_observations=int((a.n_obs - a.n_times).sum()), native_rows=8440, available_native_rows=int(native.engineering_eligible.sum()), native2018_available=int(native[native.year.eq(2018)].engineering_eligible.sum()), changed_native_region_assignments=int(changed.sum()), boundary_pins=pins, health_targets_read=False, neural_training=0, original_B2_changed=False, code_sha256=sha(__file__), protocol_sha256=sha(R / 'TRAFFIC_RECOVERY_PROTOCOL.json'), source_component_sha256=sha(OLD), output_sha256=sha(R / 'TRAFFIC_REGION_NATIVE_TRACT_YEAR.csv'))
    (R / 'TRAFFIC_RECOVERY_COMPLETE.json').write_text(json.dumps(receipt, indent=2), encoding='utf8')
    print(json.dumps({k: v for (k, v) in receipt.items() if k != 'boundary_pins'}), flush=True)
if __name__ == '__main__':
    main()
