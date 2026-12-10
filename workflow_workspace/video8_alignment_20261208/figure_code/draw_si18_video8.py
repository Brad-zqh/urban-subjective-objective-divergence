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
'Discrepancy-led interpretation: independent wheel guides and taller native axes.'
from editorial_common import *
from matplotlib.patches import Wedge, Arc
from matplotlib.collections import PolyCollection
from map_norms import relative_norm
from scipy.stats import rankdata
OUT = ROOT / 'figures/discrepancy'
OUT.mkdir(parents=True, exist_ok=True)
OLD = RUN / 'postprocess/aggregate/source_data'
names = ['importance.csv', 'conditional_curves.csv', 'yearly_gradients.csv', 'local_tract_year_long.csv']
paths = [OLD / n for n in names]
(imp, curves, annual, local) = [pd.read_csv(p) for p in paths]
wp = OLD / 'SOURCE_DATA_Perception_Wheels.csv'
wheel = pd.read_csv(wp)
paths.append(wp)
pins = {str(p): sha(p) for p in paths}
assert [len(imp), len(curves), len(annual), len(local), len(wheel)] == [512, 17920, 2560, 67520, 256]
good = local[local.supported]
years = [2014, 2017, 2020, 2023]
colors = [BLUE, DIV(0.2), DIV(0.8), RED]
marks = ['o', 's', '^', 'D']
styles = ['-', '--', ':', '-.']
cs = curves[curves.year.isin(years)].groupby(['dimension_code', 'year', 'point']).agg(x=('discrepancy', 'median'), median=('change', 'median'), q25=('change', lambda v: v.quantile(0.25)), q75=('change', lambda v: v.quantile(0.75))).reset_index()
ys = annual.groupby(['dimension_code', 'year']).gradient.agg(median='median', q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75)).reset_index()
schemes = wheel.scheme.drop_duplicates().tolist()
glimit = float(good.sensitivity.abs().max())
gnorm = SymLogNorm(linthresh=0.005, linscale=0.8, vmin=-glimit, vmax=glimit)
annual_limit = float(ys['median'].abs().max())
anorm = SymLogNorm(linthresh=0.001, linscale=0.8, vmin=-annual_limit, vmax=annual_limit)
HEIGHT = 296
f = fig(HEIGHT)
f._target_height_mm = HEIGHT
f._letter_offset_mm = -0.3
wheel_ranges = []
wheel_label_records = []
FULL = dict(zip(DIM, DN))
WRAP = dict(zip(DIM, DN))
construct_names = {'M': 'shared level', 'D': 'discrepancy', 'O': 'objective', 'S': 'subjective'}
mean_limit = float(imp.mean_gradient.abs().max())
inorm = SymLogNorm(linthresh=0.001, linscale=0.7, vmin=-mean_limit, vmax=mean_limit)
order = imp.groupby('dimension_code').share.median().sort_values(ascending=False).index.tolist()
a = ax(f, 24, 79, 34, 27, 'Relative sensitivity', 'All512direction-level absolute discrepancy sensitivity shares')
share_norm = Normalize(0, 100)
for (i, dim) in enumerate(order):
    part = imp[imp.dimension_code.eq(dim)]
    v = part.share.to_numpy()
    q = np.quantile(v, [0.25, 0.5, 0.75])
    a.scatter(v, i + (np.arange(64) * 0.61803398875 % 1 - 0.5) * 0.3, s=6.5, c=(rankdata(v) - 0.5) / len(v) * 100, cmap=DIV, norm=share_norm, alpha=0.9, lw=0)
    a.plot(q[[0, 2]], [i, i], color='#20252B', lw=1.1)
    a.scatter(q[1], i, s=13, fc='white', ec='#20252B', lw=0.6, zorder=4)
a.set(yticks=range(8), yticklabels=[DN[DIM.index(d)] for d in order], ylim=(7.6, -0.6), xlim=(0, imp.share.max() * 1.04), xlabel='Sensitivity share (%)', ylabel='Dimension')
a.spines['left'].set_visible(False)
a.tick_params(axis='y', length=0, pad=0.7)
c = f.colorbar(mpl.cm.ScalarMappable(norm=share_norm, cmap=DIV), cax=a.inset_axes([1.045, 0, 0.035, 1]))
c.set_ticks([0, 50, 100])
c.ax.yaxis.set_major_formatter(FuncFormatter(lambda z, _: f'{z:g}'))
c.ax.tick_params(labelsize=5.1, length=0.5, pad=0.4)
c.outline.set_linewidth(0.3)
c.minorticks_off()
c.ax.set_title('Within-dimension\npercentile', fontsize=5.1, pad=2)
f._bars += 1
local_summaries = []
for dim in DIM:
    v = good.loc[good.dimension_code.eq(dim), 'sensitivity'].to_numpy()
    (lo, med, hi) = np.quantile(v, [0.25, 0.5, 0.75])
    local_summaries.append(dict(dimension_code=dim, n=len(v), q25=lo, median=med, q75=hi, median_absolute=float(np.median(np.abs(v)))))
effect = pd.DataFrame(local_summaries).set_index('dimension_code').loc[order].reset_index()
a = ax(f, 85, 79, 34, 27, 'Direction and spatial spread', 'Median local discrepancy gradients and middle50% of all dimension-specific supported tract-years')
for (i, r) in enumerate(effect.itertuples()):
    xx = np.linspace(r.q25, r.q75, 150)
    gradient_line(a, xx, np.full_like(xx, i), gnorm, lw=3, by='x')
    a.scatter(r.median, i, s=16, c=[DIV(gnorm(r.median))], ec='#40474F', lw=0.5, zorder=4)
zero(a)
a.set(yticks=range(8), yticklabels=[DN[DIM.index(d)] for d in order], ylim=(7.6, -0.6), xlabel='')
a.tick_params(axis='y', length=0)
a.spines['left'].set_visible(False)
bound = float(np.abs(effect[['q25', 'q75']]).to_numpy().max()) * 1.12
a.set_xlim(-bound, bound)
c = f.colorbar(mpl.cm.ScalarMappable(norm=gnorm, cmap=DIV), cax=a.inset_axes([1.045, 0, 0.035, 1]))
c.set_ticks([-glimit, 0, glimit])
c.ax.yaxis.set_major_formatter(FuncFormatter(lambda z, _: f'{z:.2g}'))
c.ax.tick_params(labelsize=5.1, length=0.5, pad=0.4)
c.outline.set_linewidth(0.3)
c.minorticks_off()
c.ax.set_title('Signed\nsensitivity', fontsize=5.1, pad=2)
f._bars += 1
a = ax(f, 144, 79, 24, 27, 'Association magnitude', 'Median absolute local discrepancy gradient; not a coefficient or a share')
mnorm = relative_norm(effect.median_absolute)
for (i, r) in enumerate(effect.itertuples()):
    a.barh(i, r.median_absolute, color=DIV(mnorm(r.median_absolute)), height=0.55, lw=0)
    a.text(r.median_absolute + effect.median_absolute.max() * 0.025, i, f'{r.median_absolute:.3f}', fontsize=5.5, va='center')
a.set(yticks=range(8), yticklabels=[DN[DIM.index(d)] for d in order], ylim=(7.6, -0.6), xlim=(0, effect.median_absolute.max() * 1.4), xlabel='', ylabel='Dimension')
a.yaxis.labelpad = 0
a.spines['left'].set_visible(False)
a.tick_params(axis='y', length=0)
c = f.colorbar(mpl.cm.ScalarMappable(norm=mnorm, cmap=DIV), cax=a.inset_axes([1.045, 0, 0.035, 1]))
c.set_ticks([float(effect.median_absolute.min()), float(effect.median_absolute.max())])
c.ax.yaxis.set_major_formatter(FuncFormatter(lambda z, _: f'{z:.2g}'))
c.ax.tick_params(labelsize=5.1, length=0.5, pad=0.4)
c.outline.set_linewidth(0.3)
c.minorticks_off()
c.ax.set_title('Absolute\nsensitivity', fontsize=5.1, pad=2)
f._bars += 1
table(OUT, 'Signed_Spatial_Spread_And_Magnitude.csv', effect)
density = local_summaries
anorm = gnorm
f.legend([Line2D([], [], c=c, ls=s, marker=m, ms=2.5, lw=1) for (c, s, m) in zip(colors, styles, marks)], [str(y) for y in years], ncol=4, frameon=False, loc='upper left', bbox_to_anchor=(17 / 180, 1 - 120 / HEIGHT), fontsize=5.5, borderaxespad=0, columnspacing=0.7, handlelength=1)
limits = []
for (i, (dim, name)) in enumerate(zip(DIM, DN)):
    (row, col) = divmod(i, 4)
    a = ax(f, 15 + 43 * col, 132 + 80 * row, 29, 23, FULL[dim], f'{name}: seven saved D responses/year, common M held fixed')
    a.set_title(a.get_title(loc='left'), loc='left', fontsize=6, pad=1)
    a.tick_params(labelsize=6, pad=0.2, length=1)
    for (year, c, ls, m) in zip(years, colors, styles, marks):
        q = cs[cs.dimension_code.eq(dim) & cs.year.eq(year)].sort_values('point')
        a.fill_between(q.x, q.q25, q.q75, color=c, alpha=0.17, lw=0)
        a.plot(q.x, q['median'], c=c, ls=ls, marker=m, ms=1.6, lw=0.85)
    q = cs[cs.dimension_code.eq(dim)]
    lim = float(np.abs(q[['q25', 'q75']]).to_numpy().max()) * 1.07
    zero(a)
    zero(a, 'y')
    a.set(xlim=(cs.x.min() - 0.02, cs.x.max() + 0.02), ylim=(-lim, lim), xticks=[-0.5, 0, 0.5], ylabel='Burden change (pp)')
    a.set_xlabel('Perception discrepancy', fontsize=6, labelpad=0)
    limits.append(dict(dimension=dim, kind='conditional', range=[-lim, lim], old_height_mm=22 * 170 / 250, new_height_mm=23, width_mm=29))
    a = ax(f, 15 + 43 * col, 171 + 80 * row, 29, 20, 'Annual sensitivity', f'{name}: ten saved annual median gradients, full empirical direction IQR')
    a.set_title(a.get_title(loc='left'), loc='left', fontsize=6, pad=1)
    a.tick_params(labelsize=6, pad=0.2, length=1)
    q = ys[ys.dimension_code.eq(dim)].sort_values('year')
    segments = []
    values = []
    for j in range(len(q) - 1):
        (r, s) = (q.iloc[j], q.iloc[j + 1])
        segments.append([(r.year, r.q25), (s.year, s.q25), (s.year, s.q75), (r.year, r.q75)])
        values.append((r['median'] + s['median']) / 2)
    yearnorm = Normalize(2014, 2023)
    colour_year = (q.year.to_numpy()[:-1] + q.year.to_numpy()[1:]) / 2
    a.add_collection(PolyCollection(segments, facecolors=DIV(yearnorm(colour_year)), alpha=0.2, edgecolors='none'))
    gradient_line(a, q.year, q['median'], yearnorm, by='x', lw=1.2)
    a.scatter(q.year, q['median'], c=q.year, cmap=DIV, norm=yearnorm, s=7, ec='white', lw=0.25)
    zero(a, 'y')
    lim = float(np.abs(q[['q25', 'q75']]).to_numpy().max()) * 1.1
    a.set(xlim=(2013.5, 2023.5), ylim=(-lim, lim), xticks=[2014, 2019, 2023], xticklabels=['14', '19', '23'], ylabel='Sensitivity (pp)', xlabel='Year')
    limits.append(dict(dimension=dim, kind='annual', range=[-lim, lim], old_height_mm=17 * 170 / 250, new_height_mm=20, width_mm=29))
assert len(f._roles) == 19
table(OUT, 'Conditional_Response_Points.csv', cs)
table(OUT, 'Annual_Gradient_Summary.csv', ys)
table(OUT, 'Density_Support.csv', pd.DataFrame(density))
table(OUT, 'Discrepancy_Importance_Order.csv', imp.groupby('dimension_code').share.agg(median='median', mean='mean').loc[order].reset_index())
table(OUT, 'Importance_Point_Colours.csv', imp[['case', 'fold', 'scheme', 'dimension', 'dimension_code', 'share', 'mean_gradient']].assign(colour_value=imp.groupby('dimension_code').share.transform(lambda x: (rankdata(x) - 0.5) / len(x) * 100), colour_encoding='within-dimension importance percentile'))
caption = 'Perception-discrepancy sensitivity and conditional responses. a, Relative shares of absolute discrepancy sensitivities within each of64directions; horizontal position is the actual share and colour its within-dimension percentile. b, Signed median local sensitivity and middle50% spatial range. c, Median absolute local sensitivity. d–s, Paired conditional-response and annual-sensitivity panels for all eight environmental dimensions. Conditional profiles hold shared environmental level fixed; annual summaries retain all ten reference years. Ribbons show empirical interquartile variation across the saved directions. These local sensitivities are distinct from the integrated-gradient feature contributions in Fig.4.'
save(f, OUT, 'Discrepancy_Focused21', caption, pins, archetype='Named-feature circular bands and direction-specific signed importance points', wheel_feature_labels=wheel_label_records, summary_geometry=dict(widths_mm=[34, 34, 32], height_mm=27, panels=['relative importance', 'signed direction and spatial spread', 'median absolute magnitude']), importance_colour_scale=dict(range=[0, 100], source_field='within-dimension percentile of share', encoding='within-dimension importance rank; not sign', alpha=0.9), wheel_scales=wheel_ranges, annual_scale=dict(range=[2014, 2023], colour_field='year', annual_median_extrema=[float(ys['median'].min()), float(ys['median'].max())], scope='year identifies colour; original sensitivity remains on y axis'), local_gradient_scale=dict(range=[-glimit, glimit], linear_threshold=0.005), axes_limits_and_aspects=limits, importance_values=512, conditional_display_points=224, yearly_raw_values=2560, local_supported_values=61863, all_eight_dimensions=True, new_descriptive_fits=0)
