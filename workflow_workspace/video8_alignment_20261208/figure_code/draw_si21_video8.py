"""Operational target attainment, local response, community equity and spatial cases."""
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
from map_norms import relative_norm, signed_norm
from matplotlib.patches import PathPatch
import layout_refinement as _fig9_layout
_fig9_original_refine = _fig9_layout.refine

def _fig9_refine_with_title_clearance(fig, stem, compactify, helvetica):
    receipt = _fig9_original_refine(fig, stem, compactify, helvetica)
    moved = []
    for parent in fig.axes:
        for child in parent.child_axes:
            title = child.get_title()
            delta = {'milli-pp': 2.5, 'Year': 1.25}.get(title)
            if delta is not None:
                child.title.set_transform(child.title.get_transform() + mpl.transforms.ScaledTranslation(0, delta / 72, fig.dpi_scale_trans))
                moved.append(dict(title=title, upward_translation_pt=delta, parent_role=getattr(parent, '_data_role', '')))
    assert len(moved) == 6 and sum((x['title'] == 'milli-pp' for x in moved)) == 3
    receipt['colourbar_title_translations_pt'] = moved
    fig.canvas.draw()
    return receipt
_fig9_layout.refine = _fig9_refine_with_title_clearance

def planning_ridge(a, values, offset, norm, width=0.74, bw=0.2):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    assert len(v)
    if np.std(v) <= 1e-12:
        a.vlines(v[0], offset, offset + width, color=DIV(norm(v[0])), lw=1.2)
        return
    xx = np.linspace(v.min(), v.max(), 512)
    yy = gaussian_kde(v, bw_method=bw)(xx)
    yy = yy / yy.max() * width
    xx = np.r_[xx[0], xx, xx[-1]]
    yy = np.r_[0, yy, 0]
    rgba = DIV(np.linspace(0, 1, 512))
    rgba[:, :3] = rgba[:, :3] * 0.64 + 0.36
    rgba[:, 3] = 1
    pale = mpl.colors.LinearSegmentedColormap.from_list('response_pale', rgba, N=512)
    (xm, ym) = np.meshgrid(xx[1:-1], [offset, offset + width])
    shade = np.tile(np.asarray(norm(xx[1:-1])), (2, 1))
    fill = a.pcolormesh(xm, ym, shade, cmap=pale, vmin=0, vmax=1, shading='gouraud', rasterized=False, zorder=1)
    boundary = mpl.path.Path(np.vstack([np.column_stack([xx, offset + yy]), [xx[0], offset]]), closed=True)
    fill.set_clip_path(PathPatch(boundary, transform=a.transData))
    gradient_line(a, xx, offset + yy, norm, lw=1.1, by='x')
    q = np.quantile(v, [0.25, 0.5, 0.75])
    a.plot(q[[0, 2]], [offset + 0.1] * 2, c='#27343D', lw=0.9)
    a.scatter(q[1], offset + 0.1, s=10, c='white', ec='#27343D', lw=0.5, zorder=4)

def community_link(a, x1, x2, y):
    x = np.linspace(x1, x2, 49)
    points = np.column_stack([x, np.full(len(x), y)])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    line = LineCollection(segments, cmap=DIV, norm=Normalize(0, 1), linewidth=1.15, zorder=2)
    line.set_array(np.linspace(0, 1, len(segments)))
    a.add_collection(line)
D = RUN / 'postprocess/planning/source_data'
P = RUN / 'postprocess/planning'
files = [D / n for n in ['Unique_TractYear_Projections.parquet', 'All13_Equity.csv', 'All13_Median_Health_Equity.csv', 'TractYear_Metadata.csv']]
pins = {str(p): sha(p) for p in files}
unit = pd.read_parquet(files[0])
eq = pd.read_csv(files[1])
joint = pd.read_csv(files[2])
meta = pd.read_csv(files[3], dtype={'tract_geoid_native': 'string'})
joint = joint.merge(eq[eq.qualified].groupby(['action', 'dose', 'attribute'], as_index=False).agg(q1=('q1_change', 'median'), q4=('q4_change', 'median')), on=['action', 'dose', 'attribute'], validate='one_to_one')
actions = ['trees', 'depave', 'footways']
names = ['Canopy planting', 'Pocket greening', 'Footway infill']
scales = [1, 100, 1000]
units = ['pp', 'pp', 'm/km²']
maximum = {'trees': 10.0, 'depave': 0.02, 'footways': 0.5}
valid = unit[unit.supported]
largest = unit[[r.dose == maximum[r.action] for r in unit.itertuples()]]
effect_norm = signed_norm(valid.change)
vals = largest.pivot(index=['numeric_row', 'year'], columns='action', values='change').reset_index().merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='one_to_one')
vals['tract_id'] = vals.tract_geoid_native.str.zfill(11)
vals['tract'] = vals.tract_id
OUT = ROOT / 'figures/planning_detailed'
OUT.mkdir(parents=True, exist_ok=True)
parts = geo_prepare(vals, OUT)
yearnorm = Normalize(2014, 2023)
f = fig(300)
f._target_height_mm = 300
f._letter_offset_mm = 1.1
f._quiet_missing = True
attrnames = ['Income', 'Poverty', 'Education', 'Unemployment', 'Black share', 'Hispanic share', 'Male share', 'Children', 'Older adults', 'Transit use', 'Walk commute', 'Rent burden', 'Population']
annuals = []
gaprows = []
targetrows = []
for (col, (action, title, scale, unitlabel)) in enumerate(zip(actions, names, scales, units)):
    x = 25 + 55 * col
    data = valid[valid.action.eq(action)]
    doses = sorted(data.dose.unique())
    dn = Normalize(min(doses), max(doses))
    norm = effect_norm
    a = ax(f, x, 11, 34, 34.5, title, f'{title}: realised physical targets, empirical middle50% and nominal-target attainment')
    for dose in doses:
        values = data.loc[data.dose.eq(dose), 'realised_dose'].to_numpy() * scale
        pos = dose * scale
        width = (max(doses) - min(doses)) * scale * 0.13
        violin = a.violinplot([values], positions=[pos], widths=width, showextrema=False)
        for body in violin['bodies']:
            body.set(facecolor='none', edgecolor='#748393', alpha=0.9, linewidth=0.35)
            image = a.imshow(DIV(np.linspace(0, 1, 256))[:, None, :], extent=(pos - width / 2, pos + width / 2, 0, pos), origin='lower', aspect='auto', interpolation='bilinear', zorder=1, alpha=0.8)
            image.set_clip_path(body.get_paths()[0], a.transData)
        (lo, median, hi) = np.quantile(values, [0.25, 0.5, 0.75])
        a.plot([pos, pos], [lo, hi], color='#4A5660', lw=1.2, zorder=3)
        a.scatter(pos, values.mean(), s=13, fc='white', ec='#28313A', lw=0.55, zorder=4)
        attained = float((values >= pos - max(1e-08, abs(pos) * 1e-06)).mean())
        a.text(pos, max(pos, float(values.max())) + max(doses) * scale * 0.04, f'{attained:.1%}', fontsize=5.1, ha='center', va='bottom')
        targetrows.append(dict(action=action, dose=dose, mean_realised=float(values.mean()), display_unit=unitlabel, n=len(values), realised_q25=float(lo), realised_median=float(median), realised_q75=float(hi), nominal_target_reached_fraction=attained))
    a.plot(np.array(doses) * scale, np.array(doses) * scale, ls=':', c='#707A85', lw=0.6)
    a.set(ylim=(0, max(doses) * scale * 1.24), xticks=np.array(doses) * scale, xlabel='Nominal target (' + unitlabel + ')', ylabel='Realised target (' + unitlabel + ')')
    a.tick_params(labelsize=5.3, pad=0.5)
    a.legend([Line2D([], [], marker='o', mfc='white', mec='#28313A', ls='', ms=2.5), Line2D([], [], c='#707A85', ls=':', lw=0.6)], ['Mean', 'Target'], loc='upper left', frameon=False, fontsize=5.1, handlelength=0.8)
    a = ax(f, x, 63, 34, 34.5, 'Local burden responses', f'{title}: full supported burden-response distributions at all three doses')
    for (k, dose) in enumerate(doses):
        planning_ridge(a, data.loc[data.dose.eq(dose), 'change'], k, norm=effect_norm, width=0.74, bw=0.2)
    zero(a)
    sym(a, threshold=0.001, ticks=[-0.1, -0.01, 0, 0.01, 0.1])
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v * 1000:g}'))
    a.set(xlim=(data.change.min() * 1.05, data.change.max() * 1.05), ylim=(-0.2, 2.9), yticks=[0, 1, 2], yticklabels=[f'{d * scale:g}' for d in doses], xlabel='Burden change (milli-pp)', ylabel='Target (' + unitlabel + ')')
    a.tick_params(labelsize=5.3, pad=0.5)
    cb = f.colorbar(mpl.cm.ScalarMappable(norm=effect_norm, cmap=DIV), cax=a.inset_axes([1.045, 0, 0.025, 1]))
    cb.set_ticks([effect_norm.vmin, 0, effect_norm.vmax])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda z, _: f'{z * 1000:.0f}'))
    cb.ax.tick_params(labelsize=5.0, length=0.5, pad=0.5)
    cb.ax.set_title('milli-pp', fontsize=5, pad=2)
    cb.outline.set_linewidth(0.3)
    cb.minorticks_off()
    f._bars += 1
    a = ax(f, x, 125, 34, 43, 'Community benefit and equity', f'{title}: lowest/highest community burden response and paired absolute-gap change in all13attributes')
    jj = joint[joint.action.eq(action) & np.isclose(joint.dose, maximum[action])].set_index('attribute').reindex(ATTR)
    rr = eq[eq.qualified & eq.action.eq(action) & np.isclose(eq.dose, maximum[action])]
    for (i, attr) in enumerate(ATTR):
        row = jj.loc[attr]
        qq = rr.loc[rr.attribute.eq(attr), 'absolute_gap_change'].quantile([0.25, 0.5, 0.75]) * 1000
        a.axhline(i, color='#E5E9ED', lw=0.35, zorder=0)
        community_link(a, row.q1 * 1000, row.q4 * 1000, i - 0.19)
        a.scatter(row.q1 * 1000, i - 0.19, s=12, fc='white', ec=BLUE, lw=0.65, zorder=4)
        a.scatter(row.q4 * 1000, i - 0.19, s=12, fc=RED, ec='white', lw=0.3, marker='D', zorder=5)
        a.plot([qq.iloc[0], qq.iloc[2]], [i + 0.23, i + 0.23], c='#7C8792', lw=0.6)
        a.plot([qq.iloc[0], qq.iloc[0]], [i + 0.15, i + 0.31], c='#7C8792', lw=0.45)
        a.plot([qq.iloc[2], qq.iloc[2]], [i + 0.15, i + 0.31], c='#7C8792', lw=0.45)
        a.scatter(qq.iloc[1], i + 0.23, s=7, c='#28313A', marker='D', ec='white', lw=0.2, zorder=5)
        gaprows.append(dict(action=action, attribute=attr, gap_q25=float(qq.iloc[0]), gap_median=float(qq.iloc[1]), gap_q75=float(qq.iloc[2]), units='milli-pp'))
    zero(a)
    sym(a, threshold=0.5, ticks=[-20, -5, 0, 5, 20])
    a.set(yticks=range(13), yticklabels=attrnames, ylim=(12.65, -0.65), xlabel='Change (milli-pp)', ylabel='Community')
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0, labelsize=5.2, pad=0.5)
    a.tick_params(axis='x', labelsize=5.2, pad=0.5)
    a.legend([Line2D([], [], marker='o', mfc='white', mec=BLUE, ls='', ms=2.5), Line2D([], [], marker='D', c=RED, ls='', ms=2.5), Line2D([], [], marker='D', c='#28313A', ls='-', lw=0.5, ms=2.2)], ['Lowest 25%', 'Highest 25%', 'Gap: median + middle 50%'], ncol=1, loc='lower left', bbox_to_anchor=(-0.02, 1.015), frameon=False, fontsize=5.1, handlelength=0.8, handletextpad=0.3, labelspacing=0.25, borderaxespad=0)
    a = ax(f, x, 193, 34, 34.5, 'Annual maximum-dose response', f'{title}: full ten-year maximum-dose burden-response means and empirical interquartile range')
    q = data[np.isclose(data.dose, maximum[action])].groupby('year').change.agg(mean='mean', q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
    annuals.append(q.assign(action=action))
    gradient_band(a, q.year, q.q25, q.q75, q.year, yearnorm, 0.28)
    gradient_line(a, q.year, q['mean'], yearnorm, by='x', lw=1.45)
    a.scatter(q.year, q['mean'], c=q.year, cmap=DIV, norm=yearnorm, s=11, ec='white', lw=0.3)
    zero(a, 'y')
    a.set(xticks=[2014, 2019, 2023], xlabel='Year', ylabel='Change (milli-pp)')
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v * 1000:g}'))
    a.tick_params(labelsize=5.2, pad=0.5)
    c = f.colorbar(mpl.cm.ScalarMappable(norm=yearnorm, cmap=DIV), cax=a.inset_axes([1.05, 0, 0.035, 1]))
    c.set_ticks([2014, 2019, 2023])
    c.ax.tick_params(labelsize=5.1, length=0.5, pad=0.5)
    c.ax.set_title('Year', fontsize=5.2, pad=2)
    c.outline.set_linewidth(0.3)
    f._bars += 1
    a.legend([Line2D([], [], c='#333', lw=1), Patch(fc='#ACBCD0', alpha=0.4)], ['Mean', 'Middle 50%'], loc='best', ncol=2, frameon=False, fontsize=5.1, handlelength=0.7, handletextpad=0.2, columnspacing=0.4)
tree = largest[largest.action.eq('trees') & largest.supported]
norm = effect_norm
counts = []
f.text(0.075, 1 - 219 / 267, 'Canopy planting: spatial response to the 10 pp target', fontsize=6.3)
for (col, year) in enumerate([2014, 2017, 2020, 2023]):
    a = ax(f, 25 + 115 / 3 * col, 254, 29, 36, str(year), f'Canopy planting maximum-dose native{year}spatial response')
    a.set_title(str(year), loc='left', fontsize=5.8, pad=1)
    n = geo_draw(f, a, vals, 'trees', norm, parts, year)
    c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.04, 0, 0.035, 1]), orientation='vertical')
    c.set_ticks([norm.vmin, float(norm.inverse(0.5)), norm.vmax])
    c.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x * 1000:.0f}' if abs(x * 1000) >= 100 else f'{x * 1000:.2g}'))
    c.ax.tick_params(labelsize=5.1, length=0.5, pad=0.4)
    c.outline.set_linewidth(0.3)
    c.minorticks_off()
    f._bars += 1
    counts.append(dict(year=year, n=n, missing=a._support_missing_count))
assert len(f._roles) == 16
caption = 'Operational planning measures and community responses. Columns compare canopy planting, pocket greening through de-paving, and footway infill. a–c, Realised target distributions and nominal targets in physical units; white circles show means and thick segments the empirical middle 50%. Percentages above each target give the fraction of supported native tract–years reaching that nominal target within numerical tolerance. d–f, Local burden-response distributions for all three doses. g–i, Burden changes in the lowest and highest 25% of each community attribute, together with the median and empirical interquartile range of the paired change in the absolute between-group burden gap. All 13 attributes are retained. j–l, Annual mean burden changes at the largest dose, with empirical interquartile ranges. m–p, Canopy-response maps for 2014, 2017, 2020 and 2023. Full spatial comparisons for all three measures appear in Supplementary Fig. 20. The response distributions, annual responses and maps share one zero-centred full-range colour scale: negative responses are blue and positive responses red. Dose colours identify lower, middle and upper targets; community blue/red markers identify the lowest/highest 25% groups. One milli-percentage point equals 0.001 percentage point.'
caption = caption.replace('The response distributions, annual responses and maps share one zero-centred full-range colour scale: negative responses are blue and positive responses red. Dose colours identify lower, middle and upper targets; community blue/red markers identify the lowest/highest 25% groups.', 'Response densities and maps share a zero-centred full-range scale: decreases are blue and increases red. Violin colour follows the fraction of each nominal physical target attained. Community links progress from the lowest-25% group (blue circles) to the highest-25% group (red diamonds); grey intervals summarize absolute-gap changes. Annual colours progress from 2014 (blue) to 2023 (red), with an independent year scale at right of each annual panel.')
table(OUT, 'Displayed_Realised_Targets.csv', pd.DataFrame(targetrows))
table(OUT, 'Displayed_Gap_Interquartile_Ranges.csv', pd.DataFrame(gaprows))
table(OUT, 'Displayed_Annual_Responses.csv', pd.concat(annuals))
caption = Path(_release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126/author_revision_20261201/captions/Fig_9.md')).read_text(encoding='utf-8').strip()
(HERE_CAPTION := (Path(__file__).resolve().parent / 'CAPTION.md')).write_text(caption + '\n', encoding='utf-8')
save(f, OUT, 'Fig9_Panel_Balance', caption, pins, alignment_revision=True, common_plotting_bounds_mm=[25, 169], map_colourbar_orientation='vertical-right', data_axes=16, actions=actions, community_attributes=13, registered_doses=9, maps=counts, colour_reference=norm.receipt(), new_training=False, paired_equity_statistic_preserved=True)
(OUT / 'Fig9_Panel_Balance_CAPTION.md').write_text(caption + '\n', encoding='utf-8')
