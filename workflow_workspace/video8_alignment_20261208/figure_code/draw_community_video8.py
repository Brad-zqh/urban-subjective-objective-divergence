def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import sys
from pathlib import Path
sys.path.insert(0, _release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126/author_revision_20261130/full_readthrough/mechanism_refinement/units'))
'Foreground the actual discrepancy-health inequality; new eight-domain source tables.'
from editorial_common import *
RC = [BLUE, '#8795A6', RED, '#6C7480']
OUT = ROOT / 'figures/community'
OUT.mkdir(parents=True, exist_ok=True)
p = RUN / 'postprocess/aggregate/source_data' / 'local_tract_year_long.csv'
c = RUN / 'postprocess/aggregate/source_data' / 'Graph_All13_D_Contrasts.csv'
local = pd.read_csv(p)
contrast = pd.read_csv(c)
pins = {str(z): sha(z) for z in [p, c]}
good = local[local.supported].copy()
FULL = dict(zip(DIM, DN))
labels = ['Income', 'Poverty', 'Education', 'Unemployment', 'Black population', 'Hispanic / Latino', 'Male population', 'Age under 18', 'Age 65 and over', 'Transit commuting', 'Walking commuting', 'Rent burden', 'Population']
xlabels = ['Household income (US$1,000)', 'Below poverty (%)', 'Bachelor’s degree or higher (%)', 'Unemployed (%)', 'Black population (%)', 'Hispanic / Latino (%)', 'Male population (%)', 'Population under 18 (%)', 'Population age 65+ (%)', 'Transit commuting (%)', 'Walking commuting (%)', 'Rent ≥30% of income (%)', 'Population (1,000)']
bins = []
for attr in ATTR:
    for dim in DIM:
        z = good[good.dimension_code.eq(dim) & good[attr].notna()].copy()
        x = z[attr].to_numpy(float)
        if attr == 'ses__log_income_nominal':
            x = np.exp(x) / 1000
        if attr == 'ses__population_log1p':
            x = np.expm1(x) / 1000
        z['display_x'] = x
        z['bin'] = pd.qcut(z.display_x, 8, duplicates='drop', labels=False)
        for (bi, v) in z.groupby('bin'):
            (lo, med, hi) = np.quantile(v.sensitivity, [0.25, 0.5, 0.75])
            bins.append(dict(attribute=attr, dimension_code=dim, bin=int(bi), x=float(v.display_x.median()), median=med, q25=lo, q75=hi, n=len(v), percentile=(bi + 0.5) / z['bin'].nunique() * 100))
bins = pd.DataFrame(bins)
assert len(bins.groupby(['attribute', 'dimension_code'])) == 104 and bins.groupby(['attribute', 'dimension_code']).n.sum().min() > 0
table(OUT, 'All13_All8_Baseline_Profiles.csv', bins)
table(OUT, 'All13_All8_Graph_Inequality.csv', contrast)
pnorm = Normalize(0, 100)
styles = ['-', '--', ':', '-.']
sets = [range(7), range(7, 13)]
for (page, ids) in enumerate(sets, 1):
    h = 267 if page == 1 else 246
    f = fig(h)
    f._target_height_mm = h
    f._letter_offset_mm = 1.5
    step = 36 if page == 1 else 38
    top = 14
    for (row, i) in enumerate(ids):
        attr = ATTR[i]
        y = top + row * step
        for (col, dims) in enumerate([DIM[:4], DIM[4:]]):
            a = ax(f, 17 + 59 * col, y, 36, 24, '', f'{labels[i]}: baseline perception-discrepancy sensitivity for ' + ', '.join((FULL[d] for d in dims)))
            for (j, dim) in enumerate(dims):
                z = bins[bins.attribute.eq(attr) & bins.dimension_code.eq(dim)].sort_values('bin')
                gradient_band(a, z.x, z.q25, z.q75, z.percentile, pnorm, 0.105)
                lc = gradient_line(a, z.x, z['median'], pnorm, lw=1.45 if dim == 'D4' else 1.1, by='x')
                lc.set_array((z.percentile.to_numpy()[:-1] + z.percentile.to_numpy()[1:]) / 2)
                lc.set_linestyle(styles[j])
                a.scatter(z.x, z['median'], c=z.percentile, cmap=DIV, norm=pnorm, s=7.8, ec='white', lw=0.25, zorder=4)
            z = bins[bins.attribute.eq(attr) & bins.dimension_code.isin(dims)]
            lo = min(0, float(z.q25.min()))
            hi = max(0, float(z.q75.max()))
            pad = (hi - lo) * 0.07
            a.set(ylim=(lo - pad, hi + pad), xlabel=xlabels[i])
            a.tick_params(labelsize=5.5)
            a.xaxis.set_major_locator(MaxNLocator(3))
            a.yaxis.set_major_locator(MaxNLocator(3))
            zero(a, 'y')
            a.set_ylabel('Sensitivity (pp)', fontsize=5.5, labelpad=0.8)
            a.legend([Line2D([], [], c='#333333', ls=s, lw=0.85) for s in styles], [FULL[d] for d in dims], ncol=2, loc='lower left', bbox_to_anchor=(-0.02, 1.005), fontsize=5.1, frameon=False, handlelength=0.85, handletextpad=0.25, columnspacing=0.45, borderaxespad=0)
        a = ax(f, 139, y, 32, 24, '', f'{labels[i]}: graph-induced highest25% minus lowest25% discrepancy-sensitivity changes, all eight environmental dimensions, three relations after message removal')
        z = contrast[contrast.attribute.eq(attr)]
        lim = float(np.abs(z[['q25', 'q75']]).to_numpy().max()) * 1.06
        for (k, rel) in enumerate(REL[:3]):
            for (mode, strength) in enumerate([0]):
                q = z[z.relation.eq(rel) & z.message_strength.eq(strength)].set_index('dimension_code').reindex(DIM)
                for (di, r) in enumerate(q.itertuples()):
                    yy = di + (k - 1) * 0.23
                    a.plot([r.q25, r.q75], [yy, yy], c=RC[k], lw=0.7, alpha=0.75, ls=['-', '--', ':'][k])
                    a.scatter(r.median, yy, s=11, fc=RC[k], ec='white', lw=0.25, marker='D', zorder=4)
        zero(a)
        sym(a, threshold=0.1, ticks=[-10, -1, 0, 1, 10])
        a.set(xlim=(-lim, lim), ylim=(7.65, -0.65), yticks=range(8), yticklabels=[FULL[d] for d in DIM], xlabel='Group contrast (0.001 pp)' if row == len(ids) - 1 else '')
        a.tick_params(axis='y', length=0, pad=0.7)
        a.spines['left'].set_visible(False)
        a.legend([Line2D([], [], c=c, marker='D', mfc=c, mec='white', mew=0.25, ms=2.5, lw=0.9, ls=['-', '--', ':'][j]) for (j, c) in enumerate(RC[:3])], ['Adjacent', 'Road', 'Commute'], ncol=3, loc='lower left', bbox_to_anchor=(-0.03, 1.005), fontsize=5.5, frameon=False, handlelength=0.8, handletextpad=0.2, columnspacing=0.35, borderaxespad=0)
        f.text(2.3 / 180, 1 - (y + 12) / h, labels[i], fontsize=6.5, ha='center', va='center', rotation=90)
    f.text(12 / 180, 1 - (h - 1.7) / h, 'Curves: colour follows community composition; sensitivity is percentage points per 10 discrepancy-rank points.', fontsize=5.6, va='center')
    f.text(0.24, 0.999, 'Baseline sensitivity to perception discrepancy', ha='center', va='top', fontsize=6.7)
    f.text(0.825, 0.999, 'Graph-induced group contrast', ha='center', va='top', fontsize=6.5)
    stem = 'Graph_Socioeconomic21' if page == 1 else 'Graph_Demographic21'
    caption = 'Community inequality in perception-discrepancy sensitivity under the eight-domain model. Rows identify community attributes. In the first two columns, line styles distinguish four named dimensions; curves connect empirical-bin medians, and bands show the middle 50% of local sensitivities. Colour runs from low (blue) to high (red) community composition, irrespective of effect sign. Sensitivity is burden percentage points per 0.1 discrepancy rank, at fixed shared environmental level. The third column compares perturbation-induced sensitivity changes between communities in the highest 25% and lowest 25% of each attribute. Colours identify adjacent, road and commuting relations; filled diamonds denote complete message removal. Half-strength contrasts are retained in Supplementary Fig. 16. Bars show interquartile variation across overlapping directions. Group differences describe community composition, not individual effects. All eight dimensions and three relations are retained; half-strength and removal contrasts remain in Supplementary Fig. 16; empirical bands are not confidence intervals.'
    save(f, OUT, stem, caption, pins, archetype='Baseline sensitivity curves and paired graph-induced community contrasts', all13_attributes_across_two_plates=ATTR, displayed_attributes=[ATTR[i] for i in ids], all_eight_dimensions=True, baseline_profiles=len(ids) * 8, new_curve_fits=0, profile_intervals='Empirical local-gradient IQR; not confidence intervals', colour='Community percentile in curves; relation type in contrast panels', baseline_gradient_unit='pp per 0.1 perception discrepancy', graph_contrast_unit='milli-pp per 0.1 perception discrepancy', graph_contrast_rows=len(ids) * 24, displayed_strengths=[0], all624_contrasts_retained_in_supplement=True)
legend = 'Community sensitivity and graph-induced inequality. The first two columns connect empirical-bin medians of the saved model derivative of psychological distress burden with respect to perception discrepancy, holding shared environmental level fixed. One sensitivity unit is one percentage point per 0.1 discrepancy rank. The blue-to-red progression denotes low-to-high community composition, not negative-to-positive effects. Line styles identify the four named environmental dimensions in each panel. Bands are the middle 50% of local gradients; they are not fitted confidence intervals. Eight equal-count bins are requested, with tied edges merged. All supported tract–years and available attributes are retained. The right column uses existing paired, direction-level differences: the change in discrepancy sensitivity following a graph perturbation in the highest-quartile community group minus that in the lowest-quartile group. It is measured in milli-percentage points per 0.1 discrepancy. Blue, grey and red identify adjacent, road and commuting links. The main right-hand panels show filled diamonds for complete message removal. Both half-strength and removal contrasts remain in Supplementary Figure 16. Bars show the middle 50% across overlapping spatial development directions, not confidence intervals. Group membership refers to a community’s attribute composition, not an individual-level effect. The complete 624 graph contrasts remain in Supplementary Fig.16. The 39 whole-prediction graph-removal curves are retained in Supplementary Figs.3 and11. All displayed sensitivities and graph contrasts come from the saved model checkpoints. Empirical bins add no response smoothing.'
(OUT / 'EXTENDED_LEGEND.md').write_text(legend, encoding='utf8')
js(OUT / 'COMMUNITY_EQUITY_COMPLETENESS.json', dict(attributes=13, dimensions=8, baseline_profiles=104, graph_contrasts=624, saved_qualified_raw_contrast_rows=13968, baseline_support=bins.groupby(['attribute', 'dimension_code']).n.sum().to_dict().__str__(), new_training=0, new_inference=0, new_fits=0))
