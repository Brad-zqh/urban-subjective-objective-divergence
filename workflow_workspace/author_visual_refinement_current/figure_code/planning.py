def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import sys, os
U = Path(__file__).resolve().parent.parent
X = Path(_release_path('STUDY_WORKSPACE', 'video8_alignment_20261208'))
sys.path.insert(0, str(X / 'figure_code'))
os.environ.update(MPLCONFIGDIR=_release_path('RUNTIME_ROOT', 'geo_polish_mpl'), TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL')
import editorial_common as ec
ec.ROOT = U / 'figures'
'Restore the approved distributions, temporal profiles and native maps for all seven targets.'
import sys
from pathlib import Path
from editorial_common import *
import matplotlib.patheffects as pe
from matplotlib.colors import SymLogNorm

class CommonSignedNorm(SymLogNorm):

    def receipt(self):
        return dict(type='symmetric logarithmic', vmin=self.vmin, vmax=self.vmax, linear_threshold_pp=0.00025, linscale=0.6, all_targets_and_models_shared=True, full_range=True, no_value_clipping=True)
from scipy.stats import gaussian_kde
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
CURVE_DIV = LinearSegmentedColormap.from_list('ReadableRedBlue', [BLUE, '#8DB0D5', '#C3C8CE', '#E6A6A1', RED])

def save(f, out, stem, caption, pins, **extra):
    from layout_refinement import refine
    for (path, digest) in pins.items():
        assert sha(path) == digest, path
    refinement = refine(f, stem, compactify, helvetica)
    assert len(f._roles) in [13, 14, 15]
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
limit = float(data.change.abs().max())
norm = CommonSignedNorm(linthresh=0.00025, linscale=0.6, vmin=-limit, vmax=limit, base=10)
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
    c.set_ticks([norm.vmin, -0.001, 0, 0.001, norm.vmax] if isinstance(norm, CommonSignedNorm) else [norm.vmin, 0, norm.vmax])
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
f = fig(325)
f._target_height_mm = 325
f._letter_offset_mm = 1.0
for (j, model) in enumerate(models):
    a = keep(ax(f, 27 + 80 * j, 10, 54, 34, 'Primary model' if j == 0 else 'Global reference', 'Full supported local burden-response distributions for all7 maximum targets'))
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
    a = keep(ax(f, 27 + 80 * j, 64, 54, 43, 'Community equity · primary' if j == 0 else 'Community equity · global', 'Median absolute community-gap changes for all13attributes and7targets'))
    q = equity[equity.model.eq(model)]
    z = q.pivot(index='attribute', columns='action', values='gap').reindex(index=ATTR, columns=actions)
    h = q.pivot(index='attribute', columns='action', values='health').reindex(index=ATTR, columns=actions)
    assert z.notna().all().all()
    a.imshow(z.to_numpy(), cmap=DIV, norm=gapnorm, aspect='auto', interpolation='nearest')
    (yy, xx) = np.where((z.to_numpy() < 0) & (h.to_numpy() < 0))
    a.scatter(xx, yy, s=0, c='#22282D', marker='o', lw=0)
    for row0 in range(13):
        for col0 in range(7):
            v0 = float(z.iloc[row0, col0]) * 1000
            joint = bool(z.iloc[row0, col0] < 0 and h.iloc[row0, col0] < 0)
            label0 = ('≈0' if v0 == 0 else f'{v0:.2g}' if abs(v0) < 0.1 else f'{v0:.1f}') + ('*' if joint else '')
            rgba = DIV(gapnorm(v0 / 1000))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            a.text(col0, row0, label0, ha='center', va='center', fontsize=5.8, color='white' if lum < 0.48 else '#151B24')
    a.set(xticks=range(7), xticklabels=['Canopy', 'Pocket greening', 'Footways', 'Cooling', 'PM2.5 control', 'Mean speed', 'Integrated'], yticks=range(13), yticklabels=attrnames)
    a.tick_params(axis='x', rotation=60, labelsize=6, pad=0.5, length=0)
    a.tick_params(axis='y', labelsize=6, pad=0.6, length=0)
    a.spines[['top', 'bottom', 'left', 'right']].set_visible(False)
    bar(f, a, gapnorm, 'milli-pp', lambda x, _: f'{x * 1000:.0f}')
SC = dict(zip(actions, ['#3B4CC0', '#8DB0D5', '#B40426', '#E0777A', '#4E6F9D', '#8D193A', '#C53B45']))
styles = ['-', (0, (4.8, 1.8)), (0, (0.7, 1.6)), (0, (3.4, 1.2, 0.7, 1.2))]
groups = [['trees', 'depave', 'footways', 'traffic_operations'], ['cooling', 'pm25', 'integrated']]
for (j, group) in enumerate(groups):
    a = keep(ax(f, 27 + 80 * j, 134, 54, 29, '', 'Primary-model ten-year means and empirical tract-yearIQR for all7targets'))
    handles = []
    for (i, action) in enumerate(group):
        q = data[data.model.eq('primary') & data.action.eq(action)].groupby('year').change.agg(mean='mean', q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
        q['action'] = action
        annual.append(q)
        gradient_band(a, q.year, q.q25, q.q75, q.year, yearnorm, 0.1)
        line = gradient_line(a, q.year, q['mean'], yearnorm, by='x', lw=1.45)
        line.set_cmap(CURVE_DIV)
        line.set_linestyle(styles[i])
        line.set_path_effects([pe.Stroke(linewidth=2.1, foreground='white'), pe.Normal()])
        cols = CURVE_DIV(yearnorm(q.year.to_numpy()))
        a.scatter(q.year, q['mean'], marker=['o', 's', '^', 'D'][i], s=[14, 20, 22, 22][i], facecolors=cols if i in [0, 2] else 'white', edgecolors='white' if i in [0, 2] else cols, linewidths=0.4 if i in [0, 2] else 0.85, zorder=4)
        handles.append(Line2D([], [], c='#404851', ls=styles[i], marker=['o', 's', '^', 'D'][i], mfc='#404851' if i in [0, 2] else 'white', mec='#404851', mew=0.7, ms=3.4, lw=1.2))
    zero(a, 'y')
    a.set(xlim=(2013.7, 2023.3), xticks=[2014, 2019, 2023], xlabel='Year', ylabel='Burden change (milli-pp)')
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v * 1000:g}'))
    label(a)
    a.legend(handles, [short[k] for k in group], ncol=2, loc='lower left', bbox_to_anchor=(-0.015, 1.02), frameon=False, fontsize=5.9, handlelength=1.7, columnspacing=0.65, handletextpad=0.3, borderaxespad=0)
    c = f.colorbar(mpl.cm.ScalarMappable(norm=yearnorm, cmap=CURVE_DIV), cax=a.inset_axes([1.045, 0, 0.035, 1]))
    c.set_ticks([2014, 2019, 2023])
    c.ax.tick_params(labelsize=5.8, length=0.6, pad=0.5)
    c.ax.set_title('Year', fontsize=5.8, pad=2)
    c.outline.set_linewidth(0.35)
    f._bars += 1
for (i, action) in enumerate(actions):
    (row, col) = divmod(i, 4)
    a = keep(ax(f, 27 + 36 * col, 187 + 46 * row, 26, 34, short[action], f'2023 primary-model maximum-target {action} response on native tract boundaries'))
    v = mapped[mapped.model.eq('primary')]
    n = geo_draw(f, a, v, action, norm, parts['primary'], 2023)
    a.set_title(short[action], loc='left', fontsize=6.4, pad=1.5)
    a.tick_params(labelsize=5.8, pad=0.5, length=1)
    if col:
        a.tick_params(axis='y', labelleft=False)
    bar(f, a, norm, '', lambda v, _: f'{v * 1000:.0f}')
    maprows.append(dict(model='primary', action=action, year=2023, n=n, missing=a._support_missing_count))
gain_rows = []
for (i, action) in enumerate(actions):
    qq = equity[equity.model.eq('primary') & equity.action.eq(action)]
    mean = float(data.loc[data.model.eq('primary') & data.action.eq(action), 'change'].mean()) * 1000
    count = int(((qq.health < 0) & (qq.gap < 0)).sum())
    gain_rows.append(dict(action=action, mean_change_milli_pp=mean, joint_count=count, denominator=13))
f.text(137 / 180, 1 - 235 / 325, 'Nominal maximum targets', fontsize=6.3, va='top')
target_lines = ['Canopy: +10 percentage points', 'Pocket greening: 2% land area', 'Footways: +0.5 km/km²', 'Surface cooling: −2°C', 'PM2.5 control: −20%', 'Regional mean speed: +20%', 'Integrated: combined targets']
for (i, text) in enumerate(target_lines):
    f.text(137 / 180, 1 - (240 + i * 3.55) / 325, text, fontsize=5.8, va='center')
mean_ax = keep(ax(f, 43, 286, 58, 27, 'Mean projected burden change', 'Seven maximum targets: mean projected mental-distress burden change'))
joint_ax = keep(ax(f, 125, 286, 45, 27, 'Joint health–equity gains', 'Seven maximum targets: count of community comparisons with median burden and gap reductions'))
mean_limit = max((abs(r['mean_change_milli_pp']) for r in gain_rows)) * 1.27
for (i, r) in enumerate(gain_rows):
    y = 6 - i
    v = r['mean_change_milli_pp']
    count = r['joint_count']
    colour = BLUE if v < 0 else RED
    mean_ax.hlines(y, 0, v, colors=colour, lw=3.1, alpha=0.75, zorder=2)
    mean_ax.scatter(v, y, s=15, fc='white', ec=colour, lw=0.8, zorder=3)
    mean_ax.annotate(f'{v:+.1f}', (v, y), xytext=(-4 if v < 0 else 4, 0), textcoords='offset points', ha='right' if v < 0 else 'left', va='center', fontsize=5.8, color='black')
    joint_ax.hlines(y, 0, count, colors=BLUE, lw=3.1, alpha=0.75, zorder=2)
    joint_ax.scatter(count, y, s=15, fc='white', ec=BLUE, lw=0.8, zorder=3)
    joint_ax.annotate(f'{count}/13', (count, y), xytext=(4, 0), textcoords='offset points', ha='left', va='center', fontsize=5.8, color='black')
mean_ax.set(xlim=(-mean_limit, mean_limit), ylim=(-0.65, 6.65), yticks=range(7), yticklabels=names[::-1], xlabel='Burden change (milli-pp)')
zero(mean_ax)
mean_ax.spines[['top', 'right', 'left']].set_visible(False)
mean_ax.tick_params(axis='y', length=0, labelsize=6.0, pad=1)
mean_ax.tick_params(axis='x', labelsize=5.8)
mean_ax.xaxis.set_major_locator(MaxNLocator(4))
joint_ax.set(xlim=(-0.6, 13.5), ylim=(-0.65, 6.65), yticks=range(7), yticklabels=[], xticks=[0, 4, 8, 13], xlabel='Community comparisons')
joint_ax.spines[['top', 'right', 'left']].set_visible(False)
joint_ax.tick_params(axis='y', length=0)
joint_ax.tick_params(axis='x', labelsize=5.8)
mean_ax.legend([Patch(fc=BLUE), Patch(fc=RED)], ['Lower burden', 'Higher burden'], ncol=2, loc='lower left', bbox_to_anchor=(0, 1.17), frameon=False, fontsize=5.8, handlelength=0.8, columnspacing=0.7)
joint_ax.legend([Patch(fc=BLUE)], ['Burden and gap both lower'], loc='lower left', bbox_to_anchor=(0, 1.17), frameon=False, fontsize=5.8, handlelength=0.8)
table(OUT, 'Displayed_Health_Equity_Summary.csv', pd.DataFrame(gain_rows))
assert len(f._roles) == 15
caption = 'Physical-environment targets yield different projected mental-health and equity responses. a,b, Full local response distributions under the primary and global-reference specifications, at maximum targets on the same7,584tract–years. White points show means and black intervals the middle50%; zero spikes are retained. c,d, Median absolute community-gap changes for13attributes; numbers give changes in milli-pp, with finer precision near zero; ≈0 denotes a median at numerical precision, not no local response; and an asterisk marks a paired reduction in median burden and median absolute gap. e,f, All ten annual primary-model mean responses, with empirical tract-yearIQRs; blue-to-red gradients show year; line styles and filled/open marker shapes identify targets; symbols are shown for all ten years. g–m, Primary-model2023responses for all seven targets on native boundaries. n,o, Aligned strategy comparisons show mean burden changes in milli-pp and the count of community comparisons with joint health–equity improvement. Full strategy names are retained; nominal maximum targets occupy the eighth map-grid position. Pocket greening is de-paving for small green spaces. For this target, median gap changes are approximately zero but their empirical ranges include reductions and increases (Supplementary Fig.21). Maps and densities share one full-range symmetric-logarithmic colour mapping, with a linear centre within ±0.25 milli-pp; unsupported geography is grey. All colourbars are independent and on the right. Perceptions and fitted parameters are fixed: changing physical conditions updates both shared level and signed gap. These projections do not isolate the health response to closing a gap. Traffic denotes a regional mean-speed target; targets have different physical units and no equal-cost ranking. One milli-pp is0.001percentage point.'
save(f, OUT, 'Fig9_Seven_Planning_Rich', caption, pins, actions=actions, models=models, common_unique_per_target=7584, primary_panels=15, map_panels=maprows, distribution_stats=display, colour_reference=norm.receipt(), new_training=0, new_inference=0, all13_attributes=True, all7_targets=True, perceptions_fixed=True)
table(OUT, 'Displayed_Distributions.csv', pd.DataFrame(display))
table(OUT, 'Displayed_Annual_Responses.csv', pd.concat(annual))
table(OUT, 'Displayed_Equity_Medians.csv', equity)
