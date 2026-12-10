"""Fig. 3: unchanged native map atlas, wider and more legible descriptive summaries.

Frozen MM held predictions only; no model fitting, inference, or primary scoring.
Runs in the user's existing project environment with all generated files on E:.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import os
import sys
from pathlib import Path
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MPLCONFIGDIR'] = _release_path('RUNTIME_ROOT', 'geo-fig3-redesign-mpl')
os.environ['TEMP'] = os.environ['TMP'] = _release_path('RUNTIME_ROOT', '.')
sys.dont_write_bytecode = True
PROJECT = Path(_release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126'))
SOURCE = PROJECT / 'figure_revision'
sys.path.insert(0, str(SOURCE))
from editorial_common import *
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from low_memory_export import activate
activate()
RUN = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_alignment_20261208'))
from map_norms import relative_norm
from scipy.stats import gaussian_kde
from matplotlib.colors import LogNorm
import fitz
OUT = Path(__file__).resolve().parent.parent / 'figures/fig3'
OUT.mkdir(parents=True, exist_ok=True)
local_layout = load_module('figure3_layout_refinement', Path(_release_path('STUDY_WORKSPACE', 'video8_alignment_20261208/figure_code/figure3_layout_refinement.py')))
sys.modules['layout_refinement'] = local_layout
MAIN = OUT / 'main'
MAIN.mkdir(exist_ok=True)
PRED = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_alignment_20261208/benchmark/scored/held_predictions.parquet'))
META = SOURCE / 'source_data/measurement/Unique_TractYear_Measurements.csv.gz'
CANON = SOURCE / 'figures/annual_atlases'
PINS = {str(p): sha(p) for p in [PRED, META, SOURCE / 'draw_prediction_atlases_revised.py', SOURCE / 'editorial_common.py', SOURCE / 'map_norms.py', Path(_release_path('STUDY_WORKSPACE', 'video8_alignment_20261208/figure_code/figure3_layout_refinement.py'))]}
catalog = json.loads((SOURCE / 'CURRENT_ARTIFACT_CATALOG.json').read_text(encoding='utf8'))
prior = next((q for q in catalog['figures'] if q['label'] == 'Fig. 3'))
assert prior['primary_panels'] == 23
raw = pd.read_parquet(PRED)
q = raw[raw.model.eq('MM')]
v = q.groupby(['numeric_row', 'year'], as_index=False).agg(observed=('observed', 'first'), predicted=('predicted', 'mean'), directions=('case', 'nunique'))
meta = pd.read_csv(META, usecols=['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage'], dtype={'tract_geoid_native': 'string'}).drop_duplicates(['numeric_row', 'year'])
v = v.merge(meta, on=['numeric_row', 'year'], validate='one_to_one')
assert len(v) == 8440
v['tract_id'] = v.tract_geoid_native.str.zfill(11)
v['tract'] = v.tract_id
v['signed_error'] = v.predicted - v.observed
v['absolute_error'] = v.signed_error.abs()
years = list(range(2014, 2024))
assert sorted(v.year.unique()) == years
CURRENT = Path(_release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126/author_revision_20261130/full_readthrough/figure3_revision'))
prior_qa = json.loads((CURRENT / 'main/Fig3_Prediction_Atlas_Redesign_QA.json').read_bytes())
frames = []
for receipt in json.loads((RUN / 'postprocess/inference/ALL_EXPLANATIONS_COMPLETE.json').read_bytes())['cases']:
    with np.load(RUN / 'postprocess/inference/inference' / receipt['case'] / 'PREDICTIONS.npz', allow_pickle=False) as arr:
        frames.append(pd.DataFrame(dict(numeric_row=arr['ids'], year=arr['year'], prediction=arr['prediction'])))
expected = pd.concat(frames, ignore_index=True).groupby(['numeric_row', 'year'], as_index=False).prediction.mean()
check = v.merge(expected, on=['numeric_row', 'year'], validate='one_to_one')
assert np.max(abs(check.predicted - check.prediction)) < 1e-05
burden = relative_norm(v[['observed', 'predicted']].to_numpy().ravel())
parts = geo_prepare(v, MAIN)
annual = []
for (year, g) in v.groupby('year'):
    s = dict(year=int(year), n=len(g), mean_error=float(g.signed_error.mean()), rmse=float(np.sqrt(np.mean(g.signed_error ** 2))), mae=float(g.absolute_error.mean()))
    for field in ['observed', 'predicted']:
        s[field + '_mean'] = float(g[field].mean())
        for per in [0, 10, 25, 50, 75, 90, 100]:
            s[f'{field}_p{per}'] = float(g[field].quantile(per / 100))
    annual.append(s)
annual = pd.DataFrame(annual)
table(MAIN, 'ALL_YEARS_PLOTTED_VALUES.csv', v)
table(MAIN, 'Annual_Distribution_and_Means.csv', annual)
table(MAIN, 'Observed_Predicted_Profile_Input.csv', v[['year', 'observed', 'predicted']])

def map_bar(f, a, norm, unit):
    ticks = [norm.vmin, float(norm.inverse(0.5)), norm.vmax]
    c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.04, 0, 0.035, 1]), orientation='vertical')
    c.set_ticks(ticks)
    c.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.2g}'))
    c.ax.tick_params(axis='y', labelsize=5.2, length=0.6, pad=0.4)
    c.ax.set_title(unit, fontsize=5.2, pad=2)
    c.outline.set_linewidth(0.3)
    c.minorticks_off()
    f._bars += 1

def basic(a):
    a.grid(axis='y', color='#D9DEE4', lw=0.35, ls='-', alpha=0.65, zorder=-4)
    a.set_axisbelow(True)
    a.tick_params(labelsize=6.2)
    a.xaxis.label.set_size(6.4)
    a.yaxis.label.set_size(6.4)

def semantic_legend(a, loc='upper left', ncol=2):
    handles = [Line2D([], [], c=BLUE, lw=1, marker='o', mfc='white', mec=BLUE, ms=3), Line2D([], [], c=RED, lw=1, ls='--', marker='D', mfc='white', mec=RED, ms=3)]
    return a.legend(handles, ['Published', 'Predicted'], ncol=ncol, loc=loc, fontsize=6, handlelength=1.7, handletextpad=0.45, columnspacing=1.5, borderpad=0.3, frameon=False)
height = 222
f = fig(height)
f._target_height_mm = height
f._letter_offset_mm = 1.1
f._quiet_missing = True
support = []
for (block, ys) in enumerate([years[:5], years[5:]]):
    for (within, (field, name)) in enumerate([('observed', 'Published'), ('predicted', 'Predicted')]):
        row = block * 2 + within
        for (col, year) in enumerate(ys):
            a = ax(f, 8 + 35.6 * col, 7 + 39 * row, 24, 32, name + ' ' + str(year), f'{name} in{year}; native tract geography')
            a.set_title(name + ' ' + str(year), loc='left', fontsize=5.5, pad=1)
            if col == 0:
                a._retain_short_title = True
            n = geo_draw(f, a, v, field, burden, parts, year)
            map_bar(f, a, burden, '%')
            support.append(dict(field=field, year=year, n=n, missing=a._support_missing_count))
assert support == prior_qa['map_support']
a = ax(f, 10, 166, 43, 38, 'Annual burden distributions', 'Annual observed and predicted native-tract distributions, means and empirical interquartile ranges')
densities = []
for (j, year) in enumerate(years):
    g = v[v.year.eq(year)]
    for (sign, field, colour) in [(-1, 'observed', BLUE), (1, 'predicted', RED)]:
        vals = g[field].to_numpy()
        yy = np.linspace(vals.min(), vals.max(), 320)
        dd = gaussian_kde(vals, bw_method=0.2)(yy)
        densities.append((j, sign, field, colour, vals, yy, dd))
peak = max((float(z[-1].max()) for z in densities))
for (j, sign, field, colour, vals, yy, dd) in densities:
    inner = j + sign * 0.025
    outer = inner + sign * (dd / peak) * 0.42
    a.fill_betweenx(yy, inner, outer, facecolor=colour, alpha=0.24, lw=0, zorder=1)
    a.plot(outer, yy, c=colour, lw=0.65, alpha=0.95, zorder=2)
    position = j + sign * 0.13
    (lo, hi) = np.quantile(vals, [0.25, 0.75])
    a.plot([position, position], [vals.min(), vals.max()], c=colour, lw=0.32, alpha=0.48, zorder=2)
    a.plot([position, position], [lo, hi], c=colour, lw=1.25, zorder=3)
    a.scatter(position, vals.mean(), s=9, fc='white', ec=colour, lw=0.65, marker='o' if field == 'observed' else 'D', zorder=4)
a.set(xlim=(-0.6, 9.6), ylim=(5, 30), xticks=range(10), xticklabels=[str(y) for y in years], yticks=[5, 10, 15, 20, 25, 30], xlabel='Year', ylabel='Prevalence (%)')
basic(a)
a._horizontal_year_ticks = False
semantic_legend(a, loc='upper left')
table(MAIN, 'Annual_Distribution_KDE.csv', pd.concat([pd.DataFrame(dict(year=years[j], field=field, prevalence=yy, density=dd, common_peak_density=peak, kde_bandwidth=0.2)) for (j, sign, field, colour, vals, yy, dd) in densities], ignore_index=True))
a = ax(f, 73, 166, 43, 38, 'Prevalence calibration', 'Pooled calibration density of all 8440 unique tract-years with empirical observed-decile summaries')
hb = a.hexbin(v.observed, v.predicted, gridsize=42, extent=(5, 30, 5, 30), mincnt=1, cmap=DIV, norm=LogNorm(vmin=1), linewidths=0, rasterized=False, zorder=1)
assert int(hb.get_array().sum()) == len(v)
hex_centres = hb.get_offsets()
table(MAIN, 'Calibration_Hexagon_Counts.csv', pd.DataFrame(dict(observed_centre=hex_centres[:, 0], predicted_centre=hex_centres[:, 1], n=hb.get_array())))
a.plot([5, 30], [5, 30], ls='--', c='#343B44', lw=0.65, zorder=2)
b = v.copy()
b['bin'] = pd.qcut(b.observed, 10, labels=False, duplicates='drop')
bins = b.groupby('bin').agg(x=('observed', 'median'), median=('predicted', 'median'), q25=('predicted', lambda x: x.quantile(0.25)), q75=('predicted', lambda x: x.quantile(0.75)), n=('predicted', 'size')).reset_index()
a.plot(bins.x, bins['median'], c='#252B33', lw=0.65, zorder=3)
a.errorbar(bins.x, bins['median'], yerr=np.vstack([bins['median'] - bins.q25, bins.q75 - bins['median']]), fmt='o', ms=2.4, mfc='white', mec='#252B33', mew=0.5, color='#252B33', lw=0.7, capsize=1.2, zorder=4)
a.set(xlim=(5, 30), ylim=(5, 30), xticks=[5, 10, 15, 20, 25, 30], yticks=[5, 10, 15, 20, 25, 30], xlabel='Published prevalence (%)', ylabel='Predicted prevalence (%)')
basic(a)
a.grid(False)
metrics = dict(n=8440, rmse=float(np.sqrt(np.mean(v.signed_error ** 2))), mae=float(v.absolute_error.mean()), r2=float(1 - np.sum(v.signed_error ** 2) / np.sum((v.observed - v.observed.mean()) ** 2)))
a.text(0.04, 0.96, f"R² = {metrics['r2']:.3f}\nRMSE = {metrics['rmse']:.2f} pp\nMAE = {metrics['mae']:.2f} pp", transform=a.transAxes, ha='left', va='top', fontsize=6.1, linespacing=1.3)
a.text(0.96, 0.03, 'n = 8,440', transform=a.transAxes, ha='right', va='bottom', fontsize=6, bbox=dict(facecolor='white', edgecolor='none', pad=0.1))
a.legend([Line2D([], [], c='#343B44', ls='--', lw=0.65), Line2D([], [], c='#252B33', marker='o', mfc='white', mec='#252B33', ms=2.4, lw=0.65)], ['1:1', 'Median\nand IQR'], loc='lower right', bbox_to_anchor=(0.99, 0.14), fontsize=5.5, handlelength=1.0, handletextpad=0.3, borderaxespad=0.1, borderpad=0.15, frameon=False, labelspacing=0.25)
c = f.colorbar(hb, cax=a.inset_axes([1.035, 0, 0.032, 1]))
c.set_label('Tract–years per hexagon', fontsize=5.8, labelpad=2)
c.ax.tick_params(labelsize=5.5, length=1, pad=1)
c.set_ticks([1, 10, 100])
c.ax.yaxis.set_major_formatter(FuncFormatter(lambda z, _: f'{z:g}'))
c.minorticks_off()
c.outline.set_linewidth(0.3)
f._bars += 1
table(MAIN, 'Calibration_Deciles.csv', bins)
js(MAIN / 'Calibration_Descriptive_Metrics.json', metrics)
a = ax(f, 136, 166, 43, 38, 'Annual mean prevalence', 'Observed and predicted annual mean prevalence across the full native-tract support')
for (field, colour, marker, ls) in [('observed', BLUE, 'o', '-'), ('predicted', RED, 'D', '--')]:
    a.plot(annual.year, annual[field + '_mean'], c=colour, marker=marker, ls=ls, lw=1.05, ms=3, mfc='white', mec=colour, mew=0.65, label=field.title(), zorder=3)
a.set(xlim=(2013.7, 2023.3), ylim=(12, 18), yticks=[12, 13, 14, 15, 16, 17, 18], xticks=years, xlabel='Year', ylabel='Mean prevalence (%)')
basic(a)
a._horizontal_year_ticks = False
semantic_legend(a, loc='upper left', ncol=1)
caption = 'Published and predicted frequent mental-distress prevalence across 2014–2023. Published values are CDC modelled frequent-distress prevalence estimates. a–t, Paired published and predicted maps for every year share the full-range prevalence colour scale, centred on the pooled median. Each map retains an independent right-side colourbar and 0–10 km scale. u, Mirrored annual distributions show published prevalence on the left (blue) and predictions on the right (red), using a common density-width scale; thin stems retain the complete tract ranges, thick bars show the empirical interquartile ranges, and circles and diamonds mark the means (803–872 tracts per year). v, Calibration of all 8,440 unique native tract–years. Hexagon colour encodes counts on a logarithmic scale; black summaries show predicted medians and interquartile ranges within published-prevalence deciles. The dashed line indicates 1:1 agreement. Pooled descriptive R², RMSE and MAE are computed after averaging held-direction ensemble predictions for each of the 8,440 tract–years. w, Annual published and predicted means; symbols and line styles distinguish the two series. All panels use those same tract–year predictions and the same complete 2014–2023 support; empirical geographic spread is shown in u.'
for artist in f.findobj():
    if hasattr(artist, 'set_rasterized'):
        artist.set_rasterized(False)
    if hasattr(artist, 'set_interpolation'):
        artist.set_interpolation('none')
        artist.set_resample(False)
save(f, MAIN, 'Fig3_Map_Dominant', caption, PINS, data_axes=23, all_years=years, unique_native_tract_years=8440, held_instances=42840, map_support=support, colour_mappings=dict(burden=burden.receipt()), new_training=False, new_primary_scoring=False, prior_primary_panels=23, standalone_SI26_unchanged=True, map_dominance_revision=True)
(MAIN / 'Fig3_Map_Dominant_CAPTION.md').write_text(caption, encoding='utf8')
qa = json.loads((MAIN / 'Fig3_Map_Dominant_QA.json').read_text(encoding='utf8'))
rects = [q['rectangle_mm'] for q in qa['roles']]
map_area = sum((r[2] * r[3] for r in rects[:20]))
summary_area = sum((r[2] * r[3] for r in rects[20:]))
qa['hierarchy_geometry'] = dict(map_area_mm2=map_area, summary_area_mm2=summary_area, map_data_area_fraction=map_area / (map_area + summary_area), map_to_summary_area_ratio=map_area / summary_area, old_map_rectangles_mm=[x['rectangle_mm'] for x in prior_qa['roles'][:20]], current_map_rectangles_mm=rects[:20], current_summary_rectangles_mm=rects[20:])
js(MAIN / 'Fig3_Map_Dominant_QA.json', qa)
assert qa['hierarchy_geometry']['map_data_area_fraction'] >= 0.7
print('MAP_DATA_AREA_FRACTION', qa['hierarchy_geometry']['map_data_area_fraction'], flush=True)
