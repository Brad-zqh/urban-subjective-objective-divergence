"""Two Yap-style relation columns: all 39 released curves, no new fits."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from matplotlib.patches import Polygon

def continuous_ribbon(a, x, low, high, mean, norm, alpha):
    """Smooth colour field clipped by the exact saved piecewise-linear bounds.

 The clip outline and data curve stay vector-editable. The high-resolution colour
 strip is embedded so PDF/SVG viewers do not create seams between180polygons.
 """
    x = np.asarray(x, float)
    low = np.asarray(low, float)
    high = np.asarray(high, float)
    mean = np.asarray(mean, float)
    assert np.all(low <= high) and np.all(np.diff(x) > 0)
    vertices = np.vstack([np.column_stack([x, low]), np.column_stack([x[::-1], high[::-1]])])
    clip = Polygon(vertices, closed=True, transform=a.transData, facecolor='none', edgecolor='none')
    grid = np.linspace(x[0], x[-1], 2048)
    rgba = DIV(norm(np.interp(grid, x, mean)))[None, :, :]
    field = a.imshow(rgba, extent=(x[0], x[-1], float(low.min()), float(high.max())), origin='lower', interpolation='bilinear', aspect='auto', alpha=alpha, zorder=1)
    field.set_clip_path(clip)
    return field
OUT = ROOT / 'figures/graph_removal'
OUT.mkdir(parents=True, exist_ok=True)
OLD = RUN / 'postprocess/aggregate/source_data'
files = [OLD / n for n in ['Graph_All13_Cubic_Curves.csv', 'Graph_All13_Cubic_Stats.csv', 'Graph_All13_D_Contrasts.csv', 'graph_doses.csv']]
(cs, stats, contrasts, doses) = [pd.read_csv(p) for p in files]
pins = {str(p): sha(p) for p in files}
assert len(cs) == 7020 and len(stats) == 39 and (contrasts.attribute.nunique() == 13)
sets = [list(range(7)), list(range(7, 13))]
all_roles = []
marker_records = []
for (page, indices) in enumerate(sets, 1):
    height = 223 if page == 1 else 197
    f = fig(height)
    f._target_height_mm = height
    f._letter_offset_mm = 1.5
    rows = len(indices)
    step = 29.8
    top = 15
    for (row, i) in enumerate(indices):
        (attr, name) = (ATTR[i], AN[i])
        whole = cs[cs.attribute.eq(attr)]
        low = min(0.0, float(whole.lo90.min()))
        high = max(0.0, float(whole.hi90.max()))
        padding = (high - low) * 0.055
        ylimits = (low - padding, high + padding)
        clim = float(whole['mean'].abs().max())
        cnorm = Normalize(0, 100)
        for (col, (rel, rname, color)) in enumerate(zip(REL[:3], RN[:3], RC[:3])):
            a = ax(f, 18 + 56 * col, top + step * row, 40, 18.5, name, f'{name}: complete released {rname} receiving-only removal-response curve,180 points')
            a.set_title(name if col == 0 else '', loc='left', fontsize=6, pad=1)
            q = whole[whole.relation.eq(rel)].sort_values('x')
            assert len(q) == 180
            continuous_ribbon(a, q.x * 100, q.lo90, q.hi90, q.x * 100, cnorm, 0.18)
            continuous_ribbon(a, q.x * 100, q.lo50, q.hi50, q.x * 100, cnorm, 0.38)
            gradient_line(a, q.x * 100, q['mean'], cnorm, lw=1.3, by='x')
            summary = stats[stats.attribute.eq(attr) & stats.relation.eq(rel)]
            assert len(summary) == 1
            summary = summary.iloc[0]
            for (location, response) in [('p10', 'response_p10'), ('p90', 'response_p90')]:
                xx = float(summary[location]) * 100
                yy = float(summary[response])
                a.scatter(xx, yy, s=10, fc=DIV(cnorm(xx)), ec='white', lw=0.35, zorder=4)
            delta = float(summary.p90_minus_p10)
            assert np.isclose(delta, summary.response_p90 - summary.response_p10, rtol=1e-12, atol=1e-10)
            a.text(1.0, 1.05, 'Δ90−10 = ' + f'{delta:+.2g}', transform=a.transAxes, ha='right', va='bottom', fontsize=5.5)
            marker_records.append(dict(attribute=attr, relation=rel, p10=float(summary.p10), p90=float(summary.p90), response_p10=float(summary.response_p10), response_p90=float(summary.response_p90), p90_minus_p10=delta, n_tract_years=int(summary.n_tract_years), n_tracts=int(summary.n_tracts)))
            zero(a, 'y')
            a.set(xlim=(0, 100), ylim=ylimits, xticks=[0, 50, 100])
            a.yaxis.set_major_locator(MaxNLocator(3))
            if col == 0:
                a.set_ylabel('')
            a.set_xlabel('Community percentile', labelpad=1)
    handles = [Patch(fc='#9AAFC5', alpha=0.22), Patch(fc='#9AAFC5', alpha=0.5), Line2D([], [], c='#222222', lw=1), Patch(fc=BLUE), Patch(fc=RED)]
    f.legend(handles, ['90% interval', '50% interval', 'Mean', 'Low percentile', 'High percentile'], ncol=5, frameon=False, loc='upper center', bbox_to_anchor=(0.51, 1 - 6 / height), fontsize=6.2, borderaxespad=0)
    assert len(f._roles) == (21 if page == 1 else 18)
    stem = 'Graph_Removal_Context21' if page == 1 else 'Graph_Removal_Demographic18'
    for (_col, _name) in enumerate(RN[:3]):
        f.text((38 + 56 * _col) / 180, 1 - 0.2 / height, _name, ha='center', va='top', fontsize=7)
    caption = 'Graph-message dependence across ' + ('socioeconomic, racial and sex composition.' if page == 1 else 'age, commuting, housing burden and population composition.') + ' Each row is one community attribute and columns separately show adjacent, road and commuting removal responses. The cubic profiles are derived from saved-model responses: 180 points each, central 98% of the observed receiver-rank distribution; x is the attribute’s fitting-reference percentile. Bands are pointwise normal 50% and 90% intervals for the fitted cubic mean, using native-vintage tract-clustered covariance. Markers use the exact saved, relation-specific p10 and p90 locations and responses. Δ90−10 is their saved response difference in milli-pp; it is not a slope or causal effect. Within each attribute the three relations share a linear y-axis spanning zero and every interval bound; ranges vary between attributes. Curves and interval ribbons use blue for lower and red for higher community percentiles, with a linear0–100scale. Their signed responses remain on the linear y-axis. All curve values and interval bounds are calculated from the new eight-domain model responses. These are receiving-only model responses. ' + ('The remaining six attributes appear in Supplementary Fig. 11; the main community figures foreground discrepancy sensitivity and graph-induced inequality.' if page == 1 else 'All 624 relation–attribute–dimension–strength contrasts remain in Supplementary Fig.16. All13attributes are retained. Temporal receiving support is zero and is documented in the spatial/temporal supplement.')
    save(f, OUT, stem, caption, pins, archetype='Aligned relation columns derived from Nature Health Fig.4', all13_attributes_across_two_plates=ATTR, displayed_attributes=[ATTR[i] for i in indices], curves_in_plate=rows * 3, curve_points=rows * 3 * 180, existing_total_curve_points=7020, new_descriptive_fits=0, saved_descriptive_curves=39, full_interval_tails=True, per_attribute_relation_common_y=True, y_axis='Linear; full row-specific interval range with zero', ribbon_export='2048column continuous colour field; exact vector clipping bounds and editable data lines', full_D_contrasts=False, all_contrasts_retained_in_supplement=True)
    all_roles.append({'stem': stem, 'attributes': [ATTR[i] for i in indices], 'panels': 21 if page == 1 else 18})
js(OUT / 'GRAPH_FAMILY_COMPLETENESS.json', {'plates': all_roles, 'all13_attributes': True, 'all39_curves': True, 'all7020_curve_points': True, 'all624_D_contrasts': True, 'new_fits': 0, 'saved_fitted_curves': 39})
table(OUT, 'Saved_P10_P90_Annotations.csv', pd.DataFrame(marker_records))
assert len(marker_records) == 39
