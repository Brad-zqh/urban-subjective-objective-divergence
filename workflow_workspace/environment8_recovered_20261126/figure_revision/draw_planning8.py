"""Practical measures: local keys, complete community comparisons, four map years."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
P = RUN / 'postprocess/planning'
D = P / 'source_data'
OUT = ROOT / 'figures/planning'
OUT.mkdir(parents=True, exist_ok=True)
files = [D / n for n in ['Unique_TractYear_Projections.parquet', 'All13_Equity.csv', 'All13_Median_Health_Equity.csv', 'Action_Dose_Summary.csv', 'TractYear_Metadata.csv']]
pins = {str(p): sha(p) for p in files}
unit = pd.read_parquet(files[0])
equity = pd.read_csv(files[1])
joint = pd.read_csv(files[2])
summary = pd.read_csv(files[3])
meta = pd.read_csv(files[4], dtype={'tract_geoid_native': 'string'})
protocol = json.loads((P / 'FROZEN_PROTOCOL.json').read_bytes())
actions = ['trees', 'depave', 'footways']
titles = ['Canopy expansion', 'De-paving + pocket green', 'Footway provision']
mult = [1, 100, 1000]
doses = {a['id']: a['doses'][-1] for a in protocol['actions']}
valid = unit[unit.supported]
largest = unit[[r.dose == doses[r.action] for r in unit.itertuples()]]
pair = joint[[r.dose == doses[r.action] for r in joint.itertuples()]]
eq = equity[[r.dose == doses[r.action] for r in equity.itertuples()]]
qualified = eq[eq.qualified]
vals = largest.pivot(index=['numeric_row', 'year'], columns='action', values='change').reset_index().merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='one_to_one')
vals['tract_id'] = vals.tract_geoid_native.astype('string').str.zfill(11)
vals['tract'] = vals.tract_id
parts = geo_prepare(vals, OUT)
f = fig(225)
f._target_height_mm = 225
f._letter_offset_mm = 1.5
counts = []
display = []
annual = []
milli = FuncFormatter(lambda v, _: f'{v * 1000:.3g}')
names = ['Income', 'Poverty', 'Education', 'Unemployment', 'Black population', 'Hispanic / Latino', 'Male population', 'Age under 18', 'Age 65+', 'Transit commute', 'Walk commute', 'Rent burden', 'Population']

def key(a, handles, labels, ncol=1):
    a.legend(handles, labels, ncol=ncol, loc='lower left', bbox_to_anchor=(-0.02, 1.015), fontsize=5.5, frameon=False, borderaxespad=0, handlelength=0.8, handletextpad=0.3, columnspacing=0.6, labelspacing=0.05)
for (col, (action, title, scale)) in enumerate(zip(actions, titles, mult)):
    x0 = 23 + 56 * col
    w = 31
    q = summary[summary.action.eq(action)].sort_values('dose')
    xx = q.dose.to_numpy() * scale
    dn = Normalize(float(xx.min()), float(xx.max()))
    a = ax(f, x0, 12, w, 18, title, f'{action}: all three registered physical doses, exact burden means and IQRs')
    a.set_title(title, loc='left', fontsize=6, pad=10)
    gradient_band(a, xx, q.q25, q.q75, xx, dn, 0.18)
    gradient_line(a, xx, q.mean_change, dn, lw=1.25, by='x')
    a.scatter(xx, q.mean_change, c=xx, cmap=DIV, norm=dn, s=11, ec='white', lw=0.3)
    zero(a, 'y')
    a.yaxis.set_major_formatter(milli)
    a.set(xticks=xx, xlabel=['Canopy target (pp)', 'Area converted (pp)', 'Footway m / km²'][col], ylabel='Burden change')
    key(a, [Line2D([], [], c='#333333', lw=1), Patch(fc='#AABCD0', alpha=0.3)], ['Mean', 'Middle 50%'], 2)
    a = ax(f, x0, 51, w, 31, 'Community comparison', f'{action}: lowest and highest25% of all13community attributes, exact saved subgroup medians')
    a.set_title('', loc='left')
    z = pair[pair.action.eq(action)].set_index('attribute').reindex(ATTR)
    limit = float(np.abs(z[['q1', 'q4']]).to_numpy().max()) * 1.16
    for (j, r) in enumerate(z.itertuples()):
        a.plot([r.q1, r.q4], [j, j], c='#AAB0B8', lw=0.8)
        a.scatter(r.q1, j, s=10, fc='white', ec=BLUE, lw=0.75, zorder=4)
        a.scatter(r.q4, j, s=12, fc=RED, ec='white', lw=0.25, marker='D', zorder=5)
    zero(a)
    a.set(xlim=(-limit, limit), ylim=(12.65, -0.65), yticks=range(13), yticklabels=names, xlabel='Burden change')
    a.xaxis.set_major_formatter(milli)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0, pad=0.7, labelsize=5.5)
    key(a, [Line2D([], [], marker='o', mfc='white', mec=BLUE, ls='', ms=3), Line2D([], [], marker='D', mfc=RED, mec='white', ls='', ms=3)], ['Lowest 25%', 'Highest 25%'], 2)
    a = ax(f, x0, 105, w, 20, 'Health and equity', f'{action}: all qualified direction-year results and13attribute medians; full ranges')
    a.set_title('', loc='left')
    z = pair[pair.action.eq(action)]
    raw = qualified[qualified.action.eq(action)]
    hx = float(max(raw.health_change.abs().max(), z.health.abs().max())) * 1.05
    hy = float(max(raw.absolute_gap_change.abs().max(), z.gap.abs().max())) * 1.05
    a.scatter(raw.health_change, raw.absolute_gap_change, s=1.5, c=raw.health_change, cmap=DIV, norm=SymLogNorm(linthresh=0.0001, vmin=-hx, vmax=hx), alpha=0.3, lw=0, rasterized=True)
    a.scatter(z.health, z.gap, s=16, c=z.health, cmap=DIV, norm=SymLogNorm(linthresh=0.0001, vmin=-hx, vmax=hx), ec='#24313B', lw=0.6, zorder=4)
    zero(a)
    zero(a, 'y')
    sym(a, threshold=0.0001, ticks=[-0.01, 0, 0.01])
    sym(a, 'y', threshold=5e-05, ticks=[-0.01, 0, 0.01])
    a.set(xlim=(-hx, hx), ylim=(-hy, hy), xlabel='Burden change', ylabel='Gap change')
    a.xaxis.set_major_formatter(milli)
    a.yaxis.set_major_formatter(milli)
    both = int((z.health.lt(0) & z.gap.lt(0)).sum())
    a.text(0.03, 0.03, f'{both}/13 both improve', transform=a.transAxes, fontsize=5.5, ha='left', va='bottom', bbox=dict(fc='white', ec='none', alpha=0.9, pad=0.3))
    key(a, [Line2D([], [], marker='.', c='#B5C0CA', ls='', ms=3), Line2D([], [], marker='o', mfc='white', mec='#24313B', ls='', ms=3)], ['Spatial case–year', 'Attribute median'])
    display.append(dict(action=action, joint_decreases=both, total_attributes=13, community_limit_pp=limit, display_factor=1000))
    z = largest[largest.action.eq(action) & largest.supported].groupby('year').change.agg(mean='mean', q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75), n='size').reset_index()
    annual.append(z.assign(action=action))
for (row, (action, title)) in enumerate(zip(actions, titles)):
    lim = float(valid.loc[valid.action.eq(action), 'change'].abs().max())
    norm = SymLogNorm(linthresh=0.0001, linscale=0.7, vmin=-lim, vmax=lim)
    for (col, year) in enumerate([2014, 2017, 2020, 2023]):
        x = 13 + 43 * col
        y = 139 + row * 27
        a = ax(f, x, y, 25, 22, str(year), f'{title}: {year} native boundary, saved maximum-dose burden change, explicit missing support')
        a.set_title(str(year), loc='left', fontsize=5.5, pad=1)
        n = geo_draw(f, a, vals, action, norm, parts, year)
        bar = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.09, 0, 0.045, 1]))
        bar.set_ticks([-lim, 0, lim])
        bar.ax.yaxis.set_major_formatter(milli)
        bar.ax.tick_params(labelsize=5.2, length=0.6, pad=0.5)
        bar.outline.set_linewidth(0.3)
        bar.minorticks_off()
        f._bars += 1
        counts.append(dict(action=action, year=year, n=n, missing=a._support_missing_count, scale_length_m=a._scale_bar_length_m, normalization=[-lim, lim]))
    f.text(0.015, 1 - (150 + row * 27) / 225, title, fontsize=5.7, ha='center', va='center', rotation=90)
f.text(0.03, 0.005, 'Units: 0.001 percentage point. Dose colour: blue low, red high. Maps: blue reduction, red increase. Hatching: unpaired.', fontsize=5.5, va='bottom')
assert len(f._roles) == 21 and len(counts) == 12
table(OUT, 'Displayed_Annual_Responses.csv', pd.concat(annual))
table(OUT, 'Displayed_Map_Values.csv.gz', vals)
table(OUT, 'Display_Units_And_Joint_Counts.csv', pd.DataFrame(display))
table(OUT, 'Four_Year_Map_Support.csv', pd.DataFrame(counts))
caption = 'Practical planning measures and projected health–equity responses under the eight-domain model. Columns compare canopy expansion by 2.5, 5 and 10 percentage points, de-paving with pocket green space covering 0.5%, 1% and 2% of tract area, and added footways of 100, 250 and 500 m per square kilometre. Upper panels show dose responses and empirical interquartile ranges across direction-years. Middle panels compare communities in the lowest and highest 25% of each of 13 attributes and relate mean burden change to change in the absolute between-group burden gap. The joint panels retain qualified case-year responses and attribute medians; lower-left responses improve both quantities. Twelve maps compare the maximum dose in 2014, 2017, 2020 and 2023, with separate colourbars, native boundaries, unavailable-support hatching and 0–10 km scales. Changes use 0.001 percentage-point units. Subjective perception, other indicators and saved model parameters remain fixed; these are model-projected responses to specified physical changes.'
save(f, OUT, 'Planning_ThreeActions18', caption, pins, archetype='Physical doses,13community comparisons,health–equity and four native map years per measure', all13_attributes=ATTR, registered_doses=9, map_support=counts, new8_frozen_checkpoint_inference=True, new_descriptive_fits=0)
(OUT / 'EXTENDED_LEGEND.md').write_text('Practical planning measures and model-projected responses. Canopy targets are2.5,5and10percentage points; de-paving converts0.5,1or2%of tract area; footway provision adds100,250or500metres per square kilometre. Dose panels show exact saved mean burden changes and empirical local interquartile ranges; the blue-to-red progression denotes increasing dose. Community panels compare the lowest25%(blue open circles)and highest25%(red diamonds)of each of13community attributes. A low or high attribute group is not universally an advantaged or disadvantaged group. Income, education, poverty, age and composition retain their own definitions. The source subgroup responses are independently aggregated across qualified spatial case–years; their displayed difference is not the paired inequality statistic. Health–equity panels retain all qualified case–year points and all13attribute medians. Their horizontal axis is burden change, with negative values indicating lower model-projected psychological distress; their vertical axis is change in the absolute highest-versus-lowest group burden gap, with negative values indicating a smaller gap. The lower-left quadrant represents improvement in both measures. The joint-decrease counts are recalculated from the new eight-domain action responses and are retained in Source Data. Maps use the largest registered doses in2014,2017,2020and2023. Each map has its own complete zero-centred signed colourbar, common across years for the same measure. Map blue means lower projected burden and red higher projected burden. Native-vintage geometries, missing-support hatching, outside coordinates and0–10km scale bars are retained. Units are milli-percentage points, equivalent to0.001percentage point. Annual trajectories for all ten years and dose distributions are retained in the practical-measure supplementary plate. Values and intervals are derived from new eight-domain saved-model action projections under the same physical action targets. No health outcomes or fitted parameters are changed during planning prediction.', encoding='utf8')
