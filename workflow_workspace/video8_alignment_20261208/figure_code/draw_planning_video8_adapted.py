"""Restore the approved distributions, temporal profiles and native maps for all seven targets."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import sys
from pathlib import Path
sys.path.insert(0, _release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126/figure_revision'))
from editorial_common import *
from map_norms import signed_norm
from scipy.stats import gaussian_kde
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

def save(f, out, stem, caption, pins, **extra):
    from layout_refinement import refine
    for (path, digest) in pins.items():
        assert sha(path) == digest, path
    refinement = refine(f, stem, compactify, helvetica)
    assert len(f._roles) in [13, 14]
    export(f, out, stem, dict(source_manifest=pins, native_canvas_height_mm=f._H, author_layout_refinement=refinement, **extra))
    (out / (stem + '_CAPTION.md')).write_text(caption, encoding='utf8')
OUT = ROOT / 'figures/planning'
OUT.mkdir(parents=True, exist_ok=True)
D = RUN / 'postprocess/planning7/source_data'
actions = ['trees', 'depave', 'footways', 'cooling', 'pm25', 'traffic_operations', 'integrated']
names = ['Canopy', 'Pocket greening', 'Footways', 'Surface cooling', 'PM2.5 control', 'Traffic speed', 'Integrated']
short = dict(zip(actions, names))
models = ['primary', 'global_reference']
paths = [D / n for n in ['Common_Support_All7_Unique.parquet', 'Common_Support_All7_Summary.csv', 'Common_Support_All13_Medians.csv', 'TractYear_Metadata.csv']]
pins = {str(p): sha(p) for p in paths}
raw = pd.read_parquet(paths[0])
data = raw[raw.supported].copy()
summary = pd.read_csv(paths[1])
equity = pd.read_csv(paths[2])
meta = pd.read_csv(paths[3], dtype={'tract_geoid_native': 'string'})
assert data.groupby(['model', 'action']).size().eq(7584).all() and set(data.action) == set(actions)
norm = signed_norm(data.change)
yearnorm = Normalize(2014, 2023)
attrnames = ['Income', 'Poverty', 'Education', 'Unemployment', 'Black share', 'Hispanic share', 'Male share', 'Children', 'Older adults', 'Transit use', 'Walk commute', 'Rent burden', 'Population']
assert set(ATTR) == set(equity.attribute)
mapped = data.pivot(index=['numeric_row', 'year', 'model'], columns='action', values='change').reset_index().merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='many_to_one')
mapped['tract_id'] = mapped.tract_geoid_native.str.zfill(11)
mapped['tract'] = mapped.tract_id
parts = {}
for model in models:
    folder = OUT / ('geometry_' + model)
    folder.mkdir(exist_ok=True)
    parts[model] = geo_prepare(mapped[mapped.model.eq(model)], folder)
display = []
annual = []
maprows = []

def keep(a):
    a._retain_short_title = True
    return a

def label(a):
    a.tick_params(labelsize=6.1, pad=0.6, length=1.4)

def bar(f, a, norm, title, fmt):
    c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.045, 0, 0.035, 1]))
    c.set_ticks([norm.vmin, float(norm.inverse(0.5)) if hasattr(norm, 'inverse') else 0, norm.vmax])
    c.ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    c.ax.tick_params(labelsize=5.8, length=0.6, pad=0.5)
    c.ax.set_title(title, fontsize=5.8, pad=2)
    c.outline.set_linewidth(0.35)
    c.minorticks_off()
    f._bars += 1
    return c

def density_shape(a, v, y):
    v = np.asarray(v, float)
    (lo, hi) = (float(v.min()), float(v.max()))
    if hi - lo < 1e-12:
        a.plot([lo, lo], [y, y + 0.52], c=DIV(norm(lo)), lw=1.2)
    else:
        grid = np.r_[np.linspace(lo, hi, 300), np.quantile(v, np.linspace(0, 1, 300))]
        grid = np.unique(grid)
        d = gaussian_kde(v, bw_method=0.2)(grid)
        d = d / d.max() * 0.54
        path = MplPath(np.r_[np.c_[grid, y + d], [[grid[-1], y], [grid[0], y]]])
        patch = PathPatch(path, fc='none', ec='none')
        a.add_patch(patch)
        img = a.imshow(DIV(norm(np.linspace(lo, hi, 600)))[None, :, :], extent=(lo, hi, y, y + 0.54), origin='lower', aspect='auto', interpolation='bilinear', alpha=0.78, zorder=1)
        img.set_clip_path(patch)
        gradient_line(a, grid, y + d, norm, lw=0.9, by='x')
    q = np.quantile(v, [0.25, 0.5, 0.75])
    a.plot(q[[0, 2]], [y + 0.11] * 2, c='#29353D', lw=1.05, zorder=3)
    a.scatter(v.mean(), y + 0.11, s=12, fc='white', ec='#29353D', lw=0.6, zorder=4)
    zero_fraction = float((v == 0).mean())
    if zero_fraction:
        a.plot([0, 0], [y, y + zero_fraction * 0.5], c='#29353D', lw=0.65, zorder=3)
    return dict(n=len(v), mean=float(v.mean()), median=float(q[1]), q25=float(q[0]), q75=float(q[2]), minimum=lo, maximum=hi, zero_fraction=zero_fraction)
f = fig(270)
f._target_height_mm = 270
f._letter_offset_mm = 1.0
for (j, model) in enumerate(models):
    a = keep(ax(f, 26 + 80 * j, 10, 54, 34, 'Primary model' if j == 0 else 'Global reference', 'Full supported local burden-response distributions for all7 maximum targets'))
    for (i, action) in enumerate(actions):
        v = data.loc[data.model.eq(model) & data.action.eq(action), 'change'].to_numpy()
        r = density_shape(a, v, 6 - i)
        display.append(dict(model=model, action=action, **r))
    sym(a, threshold=0.001, ticks=[-1, -0.1, -0.01, 0, 0.01, 0.1, 1])
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x * 1000:g}'))
    a.set(xlim=(float(data.change.min()) * 1.04, float(data.change.max()) * 1.04), ylim=(-0.1, 6.78), yticks=np.arange(7) + 0.15, yticklabels=names[::-1], xlabel='Burden change (milli-pp)')
    zero(a)
    a.spines['left'].set_visible(False)
    label(a)
    a.tick_params(axis='y', length=0)
    bar(f, a, norm, 'milli-pp', lambda x, _: f'{x * 1000:.0f}')
    if j == 0:
        a.legend([Line2D([], [], c='#29353D', lw=1, marker='o', mfc='white', mec='#29353D', ms=2.5)], ['Mean; middle 50%'], loc='upper left', bbox_to_anchor=(0, 1.21), frameon=False, fontsize=5.8, handlelength=1.1, borderaxespad=0)
gaplim = float(equity.gap.abs().max())
gapnorm = SymLogNorm(linthresh=0.0002, linscale=0.8, vmin=-gaplim, vmax=gaplim)
for (j, model) in enumerate(models):
    a = keep(ax(f, 26 + 80 * j, 64, 54, 36, 'Community equity · primary' if j == 0 else 'Community equity · global', 'Median absolute community-gap changes for all13attributes and7targets'))
    q = equity[equity.model.eq(model)]
    z = q.pivot(index='attribute', columns='action', values='gap').reindex(index=ATTR, columns=actions)
    h = q.pivot(index='attribute', columns='action', values='health').reindex(index=ATTR, columns=actions)
    assert z.notna().all().all()
    a.imshow(z.to_numpy(), cmap=DIV, norm=gapnorm, aspect='auto', interpolation='nearest')
    (yy, xx) = np.where((z.to_numpy() < 0) & (h.to_numpy() < 0))
    a.scatter(xx, yy, s=4, c='#22282D', marker='o', lw=0)
    a.set(xticks=range(7), xticklabels=['Canopy', 'Pocket', 'Footways', 'Cooling', 'PM2.5', 'Speed', 'Integrated'], yticks=range(13), yticklabels=attrnames)
    a.tick_params(axis='x', rotation=60, labelsize=6, pad=0.5, length=0)
    a.tick_params(axis='y', labelsize=6, pad=0.6, length=0)
    a.spines[['top', 'bottom', 'left', 'right']].set_visible(False)
    bar(f, a, gapnorm, 'milli-pp', lambda x, _: f'{x * 1000:.0f}')
styles = ['-', '--', ':', '-.']
groups = [['trees', 'depave', 'footways', 'traffic_operations'], ['cooling', 'pm25', 'integrated']]
for (j, group) in enumerate(groups):
    a = keep(ax(f, 26 + 80 * j, 126, 54, 29, '', 'Primary-model ten-year means and empirical tract-yearIQR for all7targets'))
    handles = []
    for (i, action) in enumerate(group):
        q = data[data.model.eq('primary') & data.action.eq(action)].groupby('year').change.agg(mean='mean', q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
        q['action'] = action
        annual.append(q)
        gradient_band(a, q.year, q.q25, q.q75, q.year, yearnorm, 0.14)
        line = gradient_line(a, q.year, q['mean'], yearnorm, by='x', lw=1.25)
        line.set_linestyle(styles[i])
        a.scatter(q.year, q['mean'], c=q.year, cmap=DIV, norm=yearnorm, s=8, ec='white', lw=0.2, zorder=3)
        handles.append(Line2D([], [], c='#26343E', ls=styles[i], lw=1))
    zero(a, 'y')
    a.set(xlim=(2013.7, 2023.3), xticks=[2014, 2019, 2023], xlabel='Year', ylabel='Burden change (milli-pp)')
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v * 1000:g}'))
    label(a)
    a.legend(handles, [short[k] for k in group], ncol=2, loc='lower left', bbox_to_anchor=(-0.015, 1.02), frameon=False, fontsize=5.9, handlelength=1.1, columnspacing=0.65, handletextpad=0.3, borderaxespad=0)
    c = f.colorbar(mpl.cm.ScalarMappable(norm=yearnorm, cmap=DIV), cax=a.inset_axes([1.045, 0, 0.035, 1]))
    c.set_ticks([2014, 2019, 2023])
    c.ax.tick_params(labelsize=5.8, length=0.5, pad=0.5)
    c.ax.set_title('Year', fontsize=5.8, pad=2)
    c.outline.set_linewidth(0.35)
    f._bars += 1
for (i, action) in enumerate(actions):
    (row, col) = divmod(i, 4)
    a = keep(ax(f, 23 + 40 * col, 179 + 49 * row, 29, 36, short[action], f'2023 primary-model maximum-target {action} response on native tract boundaries'))
    v = mapped[mapped.model.eq('primary')]
    n = geo_draw(f, a, v, action, norm, parts['primary'], 2023)
    a.set_title(short[action], loc='left', fontsize=6.4, pad=1.5)
    a.tick_params(labelsize=5.8, pad=0.5, length=1)
    bar(f, a, norm, '', lambda v, _: f'{v * 1000:.0f}')
    maprows.append(dict(model='primary', action=action, year=2023, n=n, missing=a._support_missing_count))
f.text(143 / 180, 1 - 230 / 270, '2023\nPrimary model\nCommon support', fontsize=6.3, va='top', linespacing=1.6)
assert len(f._roles) == 13
caption = 'Physical-environment targets yield different projected mental-health and equity responses. a,b, Full local response distributions under the primary and global-reference specifications, at maximum targets on the same7,584tract–years. White points show means and black intervals the middle50%; zero spikes are retained. c,d, Median absolute community-gap changes for13attributes; a black dot marks a paired reduction in median burden and median absolute gap. e,f, All ten annual primary-model mean responses, with empirical tract-yearIQRs; line styles identify targets and colour identifies year. g–m, Primary-model2023responses for all seven targets on native boundaries. Maps and densities share one zero-centred full-range colour mapping; unsupported geography is grey. All colourbars are independent and on the right. Perceptions and fitted parameters are fixed: changing physical conditions updates both shared level and signed gap. These projections do not isolate the health response to closing a gap. Traffic denotes a regional mean-speed target; targets have different physical units and no equal-cost ranking. One milli-pp is0.001percentage point.'
save(f, OUT, 'Fig9_Seven_Planning_Rich', caption, pins, actions=actions, models=models, common_unique_per_target=7584, primary_panels=13, map_panels=maprows, distribution_stats=display, colour_reference=norm.receipt(), new_training=0, new_inference=0, all13_attributes=True, all7_targets=True, perceptions_fixed=True)
table(OUT, 'Displayed_Distributions.csv', pd.DataFrame(display))
table(OUT, 'Displayed_Annual_Responses.csv', pd.concat(annual))
table(OUT, 'Displayed_Equity_Medians.csv', equity)
files = [D / 'Unique_TractYear_Projections.parquet']
doses = pd.read_parquet(files[0])
common = data[data.model.eq('primary') & data.action.eq('trees')][['numeric_row', 'year']].drop_duplicates()
doses = doses.merge(common, on=['numeric_row', 'year'], validate='many_to_one')
doses = doses[doses.supported]
assert doses.groupby(['model', 'action', 'dose']).size().eq(7584).all()
scales = {'trees': 1, 'depave': 100, 'footways': 1000, 'cooling': 1, 'pm25': 100, 'traffic_operations': 100, 'integrated': 1}
unitnames = {'trees': 'Canopy target (pp)', 'depave': 'Area target (%)', 'footways': 'Footway target (m/km²)', 'cooling': 'Cooling target (°C)', 'pm25': 'PM2.5 reduction (%)', 'traffic_operations': 'Speed increase (%)', 'integrated': 'Package level'}
g = fig(242)
g._target_height_mm = 242
g._letter_offset_mm = 1
doserows = []
for (i, action) in enumerate(actions):
    (row, col) = divmod(i, 4)
    a = keep(ax(g, 21 + 40 * col, 13 + 58 * row, 28, 31, short[action], f'{action}: three physical targets, both model specifications, common tract-year support'))
    for (m, colour, mark) in zip(models, [BLUE, RED], ['o', 'D']):
        q = doses[doses.action.eq(action) & doses.model.eq(m)].groupby('dose').change.agg(mean='mean', q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
        q['model'] = m
        q['action'] = action
        doserows.append(q)
        x = q.dose.to_numpy() * scales[action]
        a.fill_between(x, q.q25 * 1000, q.q75 * 1000, color=colour, alpha=0.13, lw=0)
        a.plot(x, q['mean'] * 1000, c=colour, marker=mark, ms=2.4, lw=1)
    zero(a, 'y')
    a.set(xticks=np.sort(doses.loc[doses.action.eq(action), 'dose'].unique()) * scales[action], xlabel=unitnames[action], ylabel='Burden change (milli-pp)')
    label(a)
g.legend([Line2D([], [], c=c, marker=m, lw=1, ms=2.7) for (c, m) in zip([BLUE, RED], ['o', 'D'])], ['Primary', 'Global reference'], loc='upper left', bbox_to_anchor=(0.76, 0.71), frameon=False, fontsize=6.3, handlelength=1.1)
for (i, action) in enumerate(actions):
    (row, col) = divmod(i, 4)
    a = keep(ax(g, 23 + 40 * col, 143 + 48 * row, 26, 35, short[action], f'2023 global-reference maximum-target {action} response'))
    n = geo_draw(g, a, mapped[mapped.model.eq('global_reference')], action, norm, parts['global_reference'], 2023)
    a.set_title(short[action], loc='left', fontsize=6.3, pad=1.5)
    a.tick_params(labelsize=5.8, pad=0.5, length=1)
    bar(g, a, norm, '', lambda v, _: f'{v * 1000:.0f}')
g.text(143 / 180, 1 - 199 / 242, '2023\nGlobal reference\nCommon support', fontsize=6.3, va='top', linespacing=1.5)
caption2 = 'Dose and reference-model sensitivity of seven physical-environment targets. a–g, All21doses under the primary and global-reference specifications on the same7,584tract–years. Points are means and bands empirical tract-yearIQRs, not confidence intervals. Targets retain their physical units; integrated levels combine the registered footway, cooling andPM2.5targets. h–n, Native2023maps under the global reference, using the same zero-centred full-range colour mapping as Fig.9. Unsupported geography is grey; exact zero responses remain zero. Regional traffic speed does not represent traffic calming, lower traffic volume, cleaner air or improved safety. Subjective perceptions and fitted parameters are fixed, and no equal-cost ranking is implied.'
save(g, OUT, 'SI22_Seven_Planning_Doses', caption2, {**pins, **{str(p): sha(p) for p in files}}, actions=actions, models=models, common_unique_per_dose=7584, primary_panels=14, colour_reference=norm.receipt(), new_training=0, new_inference=0)
table(OUT, 'Displayed_Dose_Responses.csv', pd.concat(doserows))
js(OUT / 'RICH_PLANNING_QA.json', dict(main_panels=13, supplement_panels=14, actions=7, doses=21, models=2, common_unique_per_target=7584, source_hashes={**pins, **{str(p): sha(p) for p in files}}, maximum_mean_check=[dict(model=m, action=a, mean=float(data.loc[data.model.eq(m) & data.action.eq(a), 'change'].mean())) for m in models for a in actions], new_training=0, new_inference=0))
