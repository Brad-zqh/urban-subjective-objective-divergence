"""Separate prediction geography from residual geography; both span the full period."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from map_norms import relative_norm, signed_norm
from matplotlib.collections import PolyCollection
from scipy.stats import gaussian_kde
import sys
OUT = ROOT / 'figures/annual_atlases'
OUT.mkdir(parents=True, exist_ok=True)
p = RUN / 'benchmark/scored/held_predictions.parquet'
mp = ROOT / 'source_data/measurement/Unique_TractYear_Measurements.csv.gz'
pins = {str(p): sha(p), str(mp): sha(mp)}
pred = pd.read_parquet(p)
q = pred[pred.model.eq('MM')]
v = q.groupby(['numeric_row', 'year'], as_index=False).agg(observed=('observed', 'first'), predicted=('predicted', 'mean'), directions=('case', 'nunique'))
meta = pd.read_csv(mp, usecols=['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage'], dtype={'tract_geoid_native': 'string'}).drop_duplicates(['numeric_row', 'year'])
v = v.merge(meta, on=['numeric_row', 'year'], validate='one_to_one')
assert len(v) == 8440
v['tract_id'] = v.tract_geoid_native.str.zfill(11)
v['tract'] = v.tract_id
v['signed_error'] = v.predicted - v.observed
v['absolute_error'] = v.signed_error.abs()
parts = geo_prepare(v, OUT)
years = list(range(2014, 2024))
yearnorm = Normalize(2014, 2023)
burden = relative_norm(v[['observed', 'predicted']].to_numpy().ravel())
error = signed_norm(v.signed_error.to_numpy())
absolute = relative_norm(v.absolute_error.to_numpy())
stats = []
quantiles = []
for (year, g) in v.groupby('year'):
    e = g.signed_error.to_numpy()
    s = dict(year=int(year), n=len(g), mean_error=e.mean(), rmse=float(np.sqrt((e * e).mean())), mae=float(abs(e).mean()))
    for name in ['observed', 'predicted', 'signed_error']:
        for percentile in [0, 10, 25, 50, 75, 90, 100]:
            s[f'{name}_p{percentile}'] = float(g[name].quantile(percentile / 100))
    stats.append(s)
    for percentile in [50, 75, 90, 95, 99, 100]:
        quantiles.append(dict(year=int(year), percentile=percentile, absolute_error=float(g.absolute_error.quantile(percentile / 100))))
annual = pd.DataFrame(stats)
quantiles = pd.DataFrame(quantiles)

def map_bar(f, a, norm, unit):
    ticks = [norm.vmin, float(norm.inverse(0.5)), norm.vmax]
    c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.06, 0, 0.05, 1]))
    c.set_ticks(ticks)
    c.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.1e}'.replace('e-0', 'e−') if 0 < abs(x) < 0.001 else f'{x:.2g}'))
    c.ax.tick_params(labelsize=5.2, length=0.5, pad=0.4)
    c.ax.set_title(unit, fontsize=5.2, pad=2)
    c.outline.set_linewidth(0.3)
    c.minorticks_off()
    f._bars += 1

def year_bar(f, a):
    c = f.colorbar(mpl.cm.ScalarMappable(norm=yearnorm, cmap=DIV), cax=a.inset_axes([1.04, 0, 0.045, 1]))
    c.set_ticks([2014, 2018, 2023])
    c.ax.tick_params(labelsize=5.2, length=0.5, pad=0.4)
    c.ax.set_title('Year', fontsize=5.2, pad=2)
    c.outline.set_linewidth(0.3)
    c.minorticks_off()
    f._bars += 1
for family in [sys.argv[1]] if len(sys.argv) > 1 else ['prediction']:
    if len(sys.argv) > 1 and family != sys.argv[1]:
        continue
    height = 278 if family == 'prediction' else 205
    f = fig(height)
    f._target_height_mm = height
    f._letter_offset_mm = 1.1
    f._quiet_missing = True
    support = []
    for (block, ys) in enumerate([years[:5], years[5:]]):
        fields = [('observed', 'Observed', burden, '%'), ('predicted', 'Predicted', burden, '%')] if family == 'prediction' else [('signed_error', 'Signed error', error, 'pp'), ('absolute_error', 'Absolute error', absolute, 'pp')]
        for (within, (field, name, norm, unit)) in enumerate(fields):
            row = block * 2 + within
            f.text(0.003, 1 - (23 + 36 * row) / height, name, rotation=90, va='center', fontsize=6)
            for (col, year) in enumerate(ys):
                a = ax(f, 9 + 36 * col, 10 + 36 * row, 18, 25, name + ' ' + str(year), f'{name} in{year}; native tract geography')
                a.set_title(name + ' ' + str(year), loc='left', fontsize=5.5, pad=1)
                n = geo_draw(f, a, v, field, norm, parts, year)
                map_bar(f, a, norm, unit)
                support.append(dict(field=field, year=year, n=n, missing=a._support_missing_count))
    if family == 'prediction':
        a = ax(f, 14, 169, 42, 41, 'Annual burden distributions', 'Observed and predicted native-tract prevalence distributions in every year')
        for (j, year) in enumerate(years):
            g = v[v.year.eq(year)]
            for (sign, field, colour) in [(-1, 'observed', BLUE), (1, 'predicted', RED)]:
                position = j + sign * 0.16
                vals = g[field].to_numpy()
                vi = a.violinplot([vals], positions=[position], widths=0.29, showextrema=False)
                for body in vi['bodies']:
                    body.set(facecolor='none', edgecolor=colour, alpha=0.8, linewidth=0.35)
                    vv = np.linspace(vals.min(), vals.max(), 384)
                    rgba = DIV(burden(vv))[:, None, :]
                    im = a.imshow(rgba, extent=(position - 0.145, position + 0.145, float(vals.min()), float(vals.max())), origin='lower', aspect='auto', interpolation='bilinear', alpha=0.62, zorder=1)
                    im.set_clip_path(body.get_paths()[0], a.transData)
                (lo, med, hi) = np.quantile(vals, [0.25, 0.5, 0.75])
                a.plot([position, position], [lo, hi], c=colour, lw=0.8)
                a.scatter(position, vals.mean(), s=5, fc='white', ec=colour, lw=0.45, marker='o' if field == 'observed' else 'D', zorder=4)
        a.set(xlim=(-0.6, 9.6), ylim=(0, 35), xticks=range(10), xticklabels=[str(y) for y in years], xlabel='Year', ylabel='Prevalence (%)')
        a.legend([Line2D([], [], marker='o', mfc='white', mec=BLUE, ls='', ms=2.6), Line2D([], [], marker='D', mfc='white', mec=RED, ls='', ms=2.6)], ['Observed', 'Predicted'], ncol=2, loc='upper left', frameon=False, fontsize=5.2, handlelength=0.7, handletextpad=0.3, columnspacing=0.5)
        map_bar(f, a, burden, '%')
        a = ax(f, 76, 169, 35, 41, 'Prevalence calibration', 'All8440native-tract predictions and observed-decile summaries')
        a.scatter(v.observed, v.predicted, s=0.7, c='#8C99A7', alpha=0.12, lw=0, rasterized=True, zorder=0)
        b = v.copy()
        b['bin'] = pd.qcut(b.observed, 10, labels=False, duplicates='drop')
        bins = b.groupby('bin').agg(x=('observed', 'median'), median=('predicted', 'median'), q25=('predicted', lambda x: x.quantile(0.25)), q75=('predicted', lambda x: x.quantile(0.75)), n=('predicted', 'size')).reset_index()
        for r in bins.itertuples():
            a.plot([r.x, r.x], [r.q25, r.q75], c='#8B969F', lw=0.8)
        gradient_band(a, bins.x, bins.q25, bins.q75, bins.x, burden, 0.2)
        gradient_line(a, bins.x, bins['median'], burden, by='x', lw=1.25)
        a.scatter(bins.x, bins['median'], c=bins.x, cmap=DIV, norm=burden, s=12, ec='white', lw=0.35, zorder=4)
        a.plot([0, 35], [0, 35], ls='--', c='#48525B', lw=0.6)
        a.set(xlim=(0, 35), ylim=(0, 35), xlabel='Observed (%)', ylabel='Predicted (%)')
        a.legend([Line2D([], [], c='#48525B', ls='--', lw=0.6), Line2D([], [], c='#8B969F', lw=0.8)], ['1:1', 'Middle 50%'], loc='upper left', frameon=False, fontsize=5.1, handlelength=0.8)
        a.text(0.97, 0.03, 'n = 8,440', transform=a.transAxes, ha='right', va='bottom', fontsize=5.5)
        map_bar(f, a, burden, '%')
        a = ax(f, 136, 169, 34, 41, 'Annual mean prevalence', 'Annual observed and predicted mean prevalence and empirical interquartile spread')
        means = v.groupby('year')[['observed', 'predicted']].mean()
        for (field, colour, label) in [('observed', BLUE, 'Observed'), ('predicted', RED, 'Predicted')]:
            a.fill_between(annual.year, annual[field + '_p25'], annual[field + '_p75'], color=colour, alpha=0.1, lw=0)
            a.plot(means.index, means[field], c=colour, lw=1.1, marker='o' if field == 'observed' else 'D', ms=2.4, label=label)
        a.set(xlabel='Year', ylabel='Mean prevalence (%)')
        a.legend(loc='upper left', frameon=False, fontsize=5.1, handlelength=0.8)
        fidelity = []
        recovery = []
        for (year, g) in v.groupby('year'):
            fidelity.append(dict(year=int(year), n=len(g), pearson=g.observed.corr(g.predicted), spearman=g.observed.corr(g.predicted, method='spearman')))
            for fraction in [0.1, 0.2, 0.3]:
                observed_high = g.observed.ge(g.observed.quantile(1 - fraction))
                predicted_high = g.predicted.ge(g.predicted.quantile(1 - fraction))
                intersection = int((observed_high & predicted_high).sum())
                recovery.append(dict(year=int(year), top_fraction=fraction, n=len(g), observed_high=int(observed_high.sum()), predicted_high=int(predicted_high.sum()), intersection=intersection, recall=intersection / int(observed_high.sum()), chance_recall=float(predicted_high.mean()), ties_retained=True))
        fidelity = pd.DataFrame(fidelity)
        recovery = pd.DataFrame(recovery)
        a = ax(f, 14, 232, 64, 31, 'Annual spatial agreement', 'Annual Pearson correlation and Spearman rank correlation of the same native-tract predictions')
        for (field, colour, marker, label) in [('pearson', BLUE, 'o', 'Pearson correlation'), ('spearman', RED, 'D', 'Spearman rank correlation')]:
            a.plot(fidelity.year, fidelity[field], color=colour, lw=1.1, marker=marker, ms=2.5, mec='white', mew=0.3, label=label)
        a.set(ylim=(0, 1), xlabel='Year', ylabel='Correlation')
        a.legend(loc='lower left', frameon=False, fontsize=5.2, handlelength=1.3)
        a = ax(f, 106, 232, 64, 31, 'High-burden tract recovery', 'Annual recall of observed highest-burden tracts at three predeclared percentile thresholds')
        grid = recovery.pivot(index='top_fraction', columns='year', values='recall').reindex(index=[0.1, 0.2, 0.3], columns=years)
        image = a.imshow(grid.to_numpy() * 100, cmap=DIV, vmin=0, vmax=100, aspect='auto', interpolation='nearest', extent=(2013.5, 2023.5, 2.5, -0.5))
        a.set(yticks=[0, 1, 2], yticklabels=['Highest 10%', 'Highest 20%', 'Highest 30%'], xticks=years, xlabel='Year', ylabel='Observed burden group')
        for (row, frac) in enumerate([0.1, 0.2, 0.3]):
            for (col, year) in enumerate(years):
                value = float(grid.loc[frac, year] * 100)
                a.text(year, row, f'{value:.0f}', ha='center', va='center', fontsize=5.1, color='white' if value > 82 or value < 18 else 'black')
        a.tick_params(axis='both', length=0)
        c = f.colorbar(image, cax=a.inset_axes([1.04, 0, 0.025, 1]))
        c.set_ticks([0, 50, 100])
        c.set_label('Recall (%)', fontsize=5.2, labelpad=1)
        c.ax.tick_params(labelsize=5.2, length=0.6, pad=0.5)
        c.outline.set_linewidth(0.3)
        f._bars += 1
        table(OUT, 'Annual_Spatial_Agreement.csv', fidelity)
        table(OUT, 'Annual_High_Burden_Recovery.csv', recovery)
        table(OUT, 'Calibration_Bin_Summaries.csv', bins)
        stem = 'Prediction_Atlas_AllYears23'
        caption = 'Observed and predicted mental-health burden across 2014–2023. a–t, Paired observed and predicted maps for every year, sharing a full-range prevalence scale centred on the pooled median. u, Annual tract distributions; circles and diamonds mark observed and predicted means, with middle-50% bars. v, All 8,440 unique tract–years and observed-decile calibration summaries. w, Annual means and empirical interquartile ribbons showing geographic variation. x, Annual Pearson and Spearman correlations. y, Recall of observed high-burden tracts within predicted high-burden sets at the highest 10%, 20% and 30% thresholds; percentile ties are retained. Cell values are percentages. Predictions average the held-direction ensembles covering each tract–year. All summaries use these same predictions; x–y are descriptive summaries. Maps have independent colourbars and 0–10 km scales.'
    else:
        a = ax(f, 14, 169, 42, 23, 'Annual error spread', 'Complete signed-error ranges and central50/80percentiles by year')
        for r in annual.itertuples():
            a.plot([r.year, r.year], [r.signed_error_p0, r.signed_error_p100], c='#B5BEC8', lw=0.45, alpha=0.7)
        gradient_band(a, annual.year, annual.signed_error_p10, annual.signed_error_p90, annual.year, yearnorm, 0.16)
        gradient_band(a, annual.year, annual.signed_error_p25, annual.signed_error_p75, annual.year, yearnorm, 0.33)
        gradient_line(a, annual.year, annual.signed_error_p50, yearnorm, by='x', lw=1.15)
        a.scatter(annual.year, annual.signed_error_p50, c=annual.year, cmap=DIV, norm=yearnorm, s=8, ec='white', lw=0.2)
        zero(a, 'y')
        a.set_yscale('symlog', linthresh=0.3, linscale=0.8)
        a.set(xticks=[2014, 2018, 2023], xlabel='Year', ylabel='Error (pp)')
        a.minorticks_off()
        a.legend([Patch(fc='#9DB2D3', alpha=0.2), Patch(fc='#9DB2D3', alpha=0.5)], ['Middle 80%', 'Middle 50%'], loc='lower left', frameon=False, fontsize=5.1, handlelength=0.8)
        a = ax(f, 76, 169, 38, 23, 'Residual distribution', 'Pooled native-tract signed residual density and complete range')
        xx = np.linspace(v.signed_error.min(), v.signed_error.max(), 600)
        yy = gaussian_kde(v.signed_error, bw_method=0.22)(xx)
        polygons = [[(xx[j], 0), (xx[j + 1], 0), (xx[j + 1], yy[j + 1]), (xx[j], yy[j])] for j in range(len(xx) - 1)]
        pc = PolyCollection(polygons, cmap=DIV, norm=error, alpha=0.4, lw=0)
        pc.set_array((xx[:-1] + xx[1:]) / 2)
        a.add_collection(pc)
        gradient_line(a, xx, yy, error, by='x', lw=1.1)
        zero(a)
        sym(a, threshold=0.3, ticks=[-5, -1, 0, 1, 5])
        a.set(xlim=(xx.min(), xx.max()), ylim=(0, yy.max() * 1.12), xlabel='Error (pp)', ylabel='Density')
        a.legend([Line2D([], [], c='#333', lw=1)], ['8,440 tract–years'], loc='upper left', frameon=False, fontsize=5.1, handlelength=0.8)
        a = ax(f, 136, 169, 34, 23, 'Absolute-error quantiles', 'Annual error quantiles including every maximum')
        for year in years:
            z = quantiles[quantiles.year.eq(year)]
            a.plot(z.percentile, z.absolute_error, c=DIV(yearnorm(year)), lw=0.8, marker='o', ms=1.7)
        a.set_yscale('symlog', linthresh=0.3, linscale=0.8)
        a.set(xticks=[50, 90, 100], xlabel='Percentile', ylabel='|Error| (pp)')
        a.minorticks_off()
        year_bar(f, a)
        stem = 'Residual_Atlas_AllYears23'
        caption = 'Prediction-error geography across2014–2023. Paired rows show signed and absolute errors for every year. Signed errors use a common zero-centred mapping with symmetric full-range magnitude anchors; blue denotes underprediction and red overprediction. Absolute-error colours run from lower to higher error, centred on the pooled median. u, Annual minimum–maximum ranges, median and central50%and80%intervals. v, The complete pooled signed-error density. w, Absolute-error quantiles from the median through each year’s maximum. Geographic coordinates, independent colourbars and0–10km scales accompany every map.'
    count = 25 if family == 'prediction' else 23
    assert len(f._roles) == count
    save(f, OUT, stem, caption, pins, data_axes=count, all_years=years, unique_native_tract_years=8440, held_instances=42840, map_support=support, colour_mappings=dict(burden=burden.receipt(), signed_error=error.receipt(), absolute_error=absolute.receipt()), new_training=False, new_primary_scoring=False)
table(OUT, 'ALL_YEARS_PLOTTED_VALUES.csv', v)
table(OUT, 'Atlas_Annual_Statistics.csv', annual)
table(OUT, 'Annual_Absolute_Error_Quantiles.csv', quantiles)
