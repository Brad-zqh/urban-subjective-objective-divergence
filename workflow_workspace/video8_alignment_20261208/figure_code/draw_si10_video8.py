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
'Eight-domain rank-target sensitivity scenarios,distinct from physical actions.'
from editorial_common import *
DATA = RUN / 'postprocess/aggregate/source_data'
OUT = ROOT / 'figures/rank_scenarios_detailed'
OUT.mkdir(parents=True, exist_ok=True)
paths = [DATA / n for n in ['planning.csv', 'planning_tract_year_instances.parquet', 'scenario_equity_all13.csv', 'tract_year_metadata.csv']]
pins = {str(p): sha(p) for p in paths}
plan = pd.read_csv(paths[0])
unit = pd.read_parquet(paths[1])
eq = pd.read_csv(paths[2])
meta = pd.read_csv(paths[3], dtype={'tract_geoid_native': 'string'})
assert unit.dimension_code.nunique() == 8 and eq.attribute.nunique() == 13
valid = unit[unit.supported]
limit = float(valid.change.abs().max())
norm = SymLogNorm(linthresh=0.001, linscale=0.8, vmin=-limit, vmax=limit)
largest = unit[unit.dose.eq(0.1)].copy()
values = largest.pivot(index=['numeric_row', 'year'], columns='dimension_code', values='change').reset_index().merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='one_to_one')
values['tract_id'] = values.tract_geoid_native.astype('string').str.zfill(11)
values['tract'] = values.tract_id
parts = geo_prepare(values, OUT)
annual = plan.groupby(['dimension_code', 'dose', 'year']).change.agg(mean='mean', q25=lambda a: a.quantile(0.25), q75=lambda a: a.quantile(0.75), n='size').reset_index()
assert annual.n.eq(32).all()
f = fig(225)
f._target_height_mm = 225
mapcounts = []
for (i, (dim, name)) in enumerate(zip(DIM, FULLNAMES)):
    (block, col) = divmod(i, 4)
    x = 13 + 43 * col
    top = 14 + 106 * block
    f.text((x + 12) / 180, 1 - (top - 8) / 225, name.replace('Regional traffic conditions', 'Regional traffic\nconditions').replace('Activity opportunity', 'Activity\nopportunity'), ha='center', va='center', fontsize=6.3, linespacing=1.05)
    for (row, year) in enumerate([2014, 2023]):
        a = ax(f, x, top + 34 * row, 25, 27, str(year), f'{name}: ten-point objective-adverse-rank target, native{year}geometry')
        n = geo_draw(f, a, values, dim, norm, parts, year)
        c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.065, 0, 0.045, 1]))
        c.set_ticks([-limit, 0, limit])
        c.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2g}'))
        c.ax.tick_params(labelsize=5.3, length=0.6, pad=0.5)
        c.outline.set_linewidth(0.3)
        c.minorticks_off()
        c.ax.set_title('pp', fontsize=5.3, pad=2)
        f._bars += 1
        mapcounts.append(dict(dimension=dim, year=year, n=n, missing=a._support_missing_count))
    a = ax(f, x, top + 72, 29, 18, 'Annual target response', f'{name}: all ten years and all three rank targets')
    for (j, dose) in enumerate([0.025, 0.05, 0.1]):
        q = annual[annual.dimension_code.eq(dim) & annual.dose.eq(dose)].sort_values('year')
        a.fill_between(q.year, q.q25, q.q75, color=DC[j], alpha=0.1, lw=0)
        a.plot(q.year, q['mean'], c=DC[j], ls=[':', '--', '-'][j], lw=0.9, marker=['^', 's', 'o'][j], ms=1.4, label=f'{dose * 100:g}points')
    zero(a, 'y')
    a.set(xlim=(2013.6, 2023.4), xticks=[2014, 2019, 2023], xticklabels=['14', '19', '23'], xlabel='Year' if block else '', ylabel='Change (pp)')
    a.legend(loc='upper left', fontsize=5.1, ncol=1, frameon=False, handlelength=0.8, labelspacing=0.1)
caption = 'Spatial and temporal sensitivity to objective-environment rank targets. All eight dimensions retain native2014and2023maps for a ten-point reduction in objective adverse rank,and all ten annual responses for2.5,5and10point targets. Every map has an independent full-range signed colourbar,native-vintage geometry,missing-support hatching and0–10km scale. Annual lines are direction means; bands are empirical direction IQRs. Subjective perception and the saved model parameters remain fixed. These standardized rank targets assess model sensitivity; operational raw-unit tree,de-paving and footway measures are evaluated separately in the main planning figure. No health outcome or parameter is refitted.'
save(f, OUT, 'Rank_Scenario_Spatial24', caption, pins, data_axes=24, dimensions=8, map_support=mapcounts, annual_cells=len(annual), rank_targets=[2.5, 5, 10], physical_intervention_claim=False)
f = fig(225)
f._target_height_mm = 225
for (i, (dim, name)) in enumerate(zip(DIM, DN)):
    (row, col) = divmod(i, 4)
    x = 13 + 43 * col
    y = 11 + 77 * row
    a = ax(f, x, y, 28, 19, name + ' · target', 'Three standardized objective-rank targets;full direction-year means and IQRs')
    q = plan[plan.dimension_code.eq(dim)].groupby('dose').change.agg(mean='mean', q25=lambda z: z.quantile(0.25), q75=lambda z: z.quantile(0.75)).reset_index()
    a.fill_between(q.dose * 100, q.q25, q.q75, color='#B4C6DA', alpha=0.35, lw=0)
    gradient_line(a, q.dose * 100, q['mean'], norm, lw=1.1)
    a.scatter(q.dose * 100, q['mean'], c=q['mean'], cmap=DIV, norm=norm, s=8, ec='white', lw=0.25, zorder=4)
    zero(a, 'y')
    a.set(xticks=[2.5, 5, 10], xlabel='Rank target (points)', ylabel='Change (pp)')
    a.legend([Line2D([], [], c='#333', marker='o', ms=2, lw=1), Patch(fc='#B4C6DA', alpha=0.35)], ['Mean', 'Middle50%'], loc='upper left', frameon=False, fontsize=5.1, handlelength=0.8, labelspacing=0.1)
    a = ax(f, x, y + 36, 28, 22, name + ' · distribution', 'All paired native tract-year rank-target projections, every dose and tail')
    for (j, dose) in enumerate([0.025, 0.05, 0.1]):
        ridge(a, valid.loc[valid.dimension_code.eq(dim) & valid.dose.eq(dose), 'change'], j, norm, width=0.7, bw=0.19)
    zero(a)
    sym(a, threshold=0.001, ticks=[-0.1, 0, 0.1])
    a.set(xlim=(-limit * 1.03, limit * 1.03), ylim=(-0.1, 3), yticks=[0, 1, 2], yticklabels=['2.5', '5', '10'], xlabel='Change (pp)', ylabel='Rank target')
for _a in list(f.axes):
    if hasattr(_a, '_data_role'):
        _c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=_a.inset_axes([1.045, 0, 0.035, 1]))
        _c.set_ticks([-limit, 0, limit])
        _c.ax.yaxis.set_major_formatter(FuncFormatter(lambda z, _: f'{z:.2g}'))
        _c.ax.tick_params(labelsize=5.1, length=0.5, pad=0.4)
        _c.outline.set_linewidth(0.3)
        _c.minorticks_off()
        f._bars += 1
qualified = eq[eq.qualified & eq.dose.eq(0.1)].copy()
summ = qualified.groupby(['attribute', 'dimension_code']).agg(health=('health_change', 'median'), gap=('absolute_gap_change', 'median')).reset_index()
assert len(summ) == 104
colours = {d: DIV(j / 7) for (j, d) in enumerate(DIM)}
for (col, field, title) in [(0, 'health', 'All 13 community burden responses'), (1, 'gap', 'All 13 community gap responses')]:
    a = ax(f, 25 + 63 * col, 172, 40, 37, title, 'All13attributes×8environmental dimensions at the largest standardized rank target')
    for (ai, attr) in enumerate(ATTR):
        z = summ[summ.attribute.eq(attr)].set_index('dimension_code').loc[DIM]
        for (j, dim) in enumerate(DIM):
            a.scatter(z.loc[dim, field], ai + (j - 3.5) * 0.055, s=5, c=[colours[dim]], lw=0, alpha=0.85)
    zero(a)
    sym(a, threshold=0.001, ticks=[-0.1, 0, 0.1])
    a.set(yticks=range(13), yticklabels=AN if col == 0 else [''] * 13, ylim=(12.6, -0.6), xlabel='Change (pp)')
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0, labelsize=5.3)
a = ax(f, 149, 172, 22, 37, 'Joint response', 'All104attribute-dimension medians in burden and absolute-gap change')
for dim in DIM:
    z = summ[summ.dimension_code.eq(dim)]
    a.scatter(z.health, z.gap, s=10, c=[colours[dim]], ec='white', lw=0.2)
zero(a)
zero(a, 'y')
sym(a, threshold=0.001, ticks=[-0.1, 0, 0.1])
sym(a, 'y', threshold=0.001, ticks=[-0.1, 0, 0.1])
a.set(xlabel='Burden change', ylabel='Gap change')
f.legend([Line2D([], [], marker='o', ls='', c=colours[d], ms=2.5) for d in DIM], DN, ncol=4, loc='upper center', bbox_to_anchor=(0.52, 1 - 218 / 225), frameon=False, fontsize=5.3, handlelength=0.7, columnspacing=0.7, labelspacing=0.2)
table(OUT, 'All104_Community_Rank_Target_Medians.csv', summ)
caption = 'Complete standardized rank-target response sensitivity across eight dimensions. Sixteen upper panels retain all three objective adverse-rank reductions and their full supported native response distributions. Mean markers and response distributions share the signed colour guide; negative responses are blue and positive responses red. Lower panels retain all13community attributes across all eight dimensions for burden response and change in the absolute highest-versus-lowest-quartile burden gap; the final panel shows all104paired health–equity medians. Negative burden and negative gap changes indicate projected improvements in the respective quantity. Community groups are defined separately within each measured attribute and are not individual-level effects. Empirical IQRs and overlapping-direction variation are descriptive. These rank-target sensitivity calculations are distinct from the operational raw-indicator planning measures.'
save(f, OUT, 'Rank_Scenario_Complete19', caption, pins, data_axes=19, dimensions=8, community_attributes=13, community_dimension_medians=104, rank_targets=[2.5, 5, 10], physical_intervention_claim=False)
