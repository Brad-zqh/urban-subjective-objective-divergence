"""Complete planning spatial comparison: three measures and four years."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from map_norms import relative_norm
D = RUN / 'postprocess/planning/source_data'
paths = [D / 'Unique_TractYear_Projections.parquet', D / 'TractYear_Metadata.csv']
pins = {str(p): sha(p) for p in paths}
unit = pd.read_parquet(paths[0])
meta = pd.read_csv(paths[1], dtype={'tract_geoid_native': 'string'})
valid = unit[unit.supported]
actions = ['trees', 'depave', 'footways']
names = ['Canopy planting', 'Pocket greening', 'Footway infill']
scales = [1, 100, 1000]
units = ['pp', 'pp', 'm/km²']
maximum = {'trees': 10.0, 'depave': 0.02, 'footways': 0.5}
largest = unit[[r.dose == maximum[r.action] for r in unit.itertuples()]].copy()
largest.loc[~largest.supported, 'change'] = np.nan
values = largest.pivot(index=['numeric_row', 'year'], columns='action', values='change').reset_index().merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='one_to_one')
values['tract_id'] = values.tract_geoid_native.str.zfill(11)
values['tract'] = values.tract_id
OUT = ROOT / 'figures/planning_supplement'
OUT.mkdir(parents=True, exist_ok=True)
parts = geo_prepare(values, OUT)
f = fig(225)
f._target_height_mm = 225
f._letter_offset_mm = 1.1
f._quiet_missing = True
ynorm = Normalize(2014, 2023)
counts = []
norms = {}
for (col, (action, name, scale, unitlabel)) in enumerate(zip(actions, names, scales, units)):
    x = 21 + 56 * col
    data = valid[valid.action.eq(action)]
    doses = sorted(data.dose.unique())
    norm = relative_norm(data.change * 1000)
    a = ax(f, x, 10, 33, 18, name + ' · annual', name + ': all ten maximum-dose annual means and empirical interquartile ranges')
    q = data[np.isclose(data.dose, maximum[action])].groupby('year').change.agg(mean='mean', q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
    gradient_band(a, q.year, q.q25 * 1000, q.q75 * 1000, q.year, ynorm, 0.25)
    gradient_line(a, q.year, q['mean'] * 1000, ynorm, by='x', lw=1.1)
    a.scatter(q.year, q['mean'] * 1000, c=q.year, cmap=DIV, norm=ynorm, s=8, ec='white', lw=0.2)
    zero(a, 'y')
    a.set(xticks=[2014, 2019, 2023], xlabel='Year', ylabel='Change (milli-pp)')
    a.legend([Line2D([], [], c='#333', lw=1), Patch(fc='#9DB3D1', alpha=0.4)], ['Mean', 'Middle 50%'], loc='best', frameon=False, fontsize=5.1, handlelength=0.7)
    a = ax(f, x, 50, 33, 19, 'Local dose responses', name + ': full distributions for every registered target')
    for (j, dose) in enumerate(doses):
        ridge(a, data.loc[data.dose.eq(dose), 'change'] * 1000, j, norm, bw=0.2, width=0.72)
    zero(a)
    sym(a, threshold=1, ticks=[-100, -10, 0, 10, 100])
    a.set(xlim=(data.change.min() * 1050, data.change.max() * 1050), ylim=(-0.1, 2.9), yticks=range(3), yticklabels=[f'{dose * scale:g}' for dose in doses], xlabel='Change (milli-pp)', ylabel='Target (' + unitlabel + ')')
for (row, (action, name)) in enumerate(zip(actions, names)):
    norm = relative_norm(largest.loc[largest.action.eq(action) & largest.supported, 'change'])
    norms[action] = norm.receipt()
    f.text(0.07, 1 - (91 + 38 * row) / 225, name + ' · largest target', fontsize=6.3)
    for (col, year) in enumerate([2014, 2017, 2020, 2023]):
        a = ax(f, 14 + 42 * col, 98 + 38 * row, 24, 26, str(year), name + f': native{year}maximum-dose spatial response')
        a.set_title(str(year), loc='left', fontsize=5.7, pad=1)
        n = geo_draw(f, a, values, action, norm, parts, year)
        bar = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.07, 0, 0.045, 1]))
        bar.set_ticks([norm.vmin, float(norm.inverse(0.5)), norm.vmax])
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x * 1000:.0f}' if abs(x * 1000) >= 100 else f'{x * 1000:.2g}'))
        bar.ax.tick_params(labelsize=5.2, length=0.5, pad=0.4)
        bar.outline.set_linewidth(0.3)
        bar.minorticks_off()
        f._bars += 1
        counts.append(dict(action=action, year=year, n=n, missing=a._support_missing_count))
f.text(0.07, 0.018, 'Map colours: lower to higher burden response; centre = each measure’s full-period median.', fontsize=5.5)
caption = 'Planning responses across measures, doses and years. Annual means and empirical interquartile ranges cover the full2014–2023period; local distributions retain all three doses per action. Twelve maps compare the largest canopy, de-paving and footway targets in2014,2017,2020and2023. Within each action, all dates share the same full-range colour mapping centred on its pooled median response. Colourbar values use milli-percentage points. Geographic coordinates, independent colourbars and0–10km scales accompany every map.'
assert len(f._roles) == 18
save(f, OUT, 'Planning_Annual_Spatial18', caption, pins, data_axes=18, registered_doses=9, maps=counts, colour_references=norms, raw_values_unchanged=True, new_model_fits=0)
