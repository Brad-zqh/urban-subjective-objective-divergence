"""New8 held-model annual predictions and complete native error maps."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
OUT = ROOT / 'figures/annual_atlases'
OUT.mkdir(parents=True, exist_ok=True)
p = RUN / 'benchmark/scored/held_predictions.parquet'
meta_path = ROOT / 'source_data/measurement/Unique_TractYear_Measurements.csv.gz'
pins = {str(p): sha(p), str(meta_path): sha(meta_path)}
allpred = pd.read_parquet(p)
q = allpred[allpred.model.eq('MM')]
assert len(q) == 42840 and (not q.duplicated(['case', 'numeric_row', 'year']).any())
assert q.groupby(['numeric_row', 'year'])['observed'].nunique().eq(1).all()
v = q.groupby(['numeric_row', 'year'], as_index=False).agg(observed=('observed', 'first'), predicted=('predicted', 'mean'), directions=('case', 'nunique'))
assert len(v) == 8440
meta = pd.read_csv(meta_path, usecols=['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage'], dtype={'tract_geoid_native': 'string'}).drop_duplicates(['numeric_row', 'year'])
v = v.merge(meta, on=['numeric_row', 'year'], validate='one_to_one')
v['tract_id'] = v.tract_geoid_native.str.zfill(11)
v['tract'] = v.tract_id
v['signed_error'] = v.predicted - v.observed
v['absolute_error'] = v.signed_error.abs()
table(OUT, 'ALL_YEARS_PLOTTED_VALUES.csv', v)
parts = geo_prepare(v, OUT)
lo = float(v[['observed', 'predicted']].min().min())
hi = float(v[['observed', 'predicted']].max().max())
common = Normalize(lo, hi)
errorbound = float(v.signed_error.abs().max())
signed = SymLogNorm(linthresh=0.2, linscale=0.8, vmin=-errorbound, vmax=errorbound)
absolute = SymLogNorm(linthresh=0.2, linscale=0.8, vmin=0, vmax=errorbound)
roles = [('observed', 'Observed', common, '%', [lo, (lo + hi) / 2, hi]), ('predicted', 'Predicted', common, '%', [lo, (lo + hi) / 2, hi]), ('signed_error', 'Signed error', signed, 'pp', [-errorbound, 0, errorbound]), ('absolute_error', 'Absolute error', absolute, 'pp', [0, errorbound / 2, errorbound])]
support = []
for (page, years) in enumerate([list(range(2014, 2019)), list(range(2019, 2024))]):
    f = fig(185)
    f._target_height_mm = 185
    f._letter_offset_mm = 1.3
    for (row, (field, name, norm, unit, ticks)) in enumerate(roles):
        for (col, year) in enumerate(years):
            a = ax(f, 11 + 34 * col, 10 + 33 * row, 20, 25, name + ' ' + str(year), f'{name}: complete native{year}tract map from equal-direction mean held predictions')
            a.set_title(name + ' ' + str(year), loc='left', fontsize=5.6, pad=1)
            n = geo_draw(f, a, v, field, norm, parts, year)
            c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.05, 0, 0.045, 1]))
            c.set_ticks(ticks)
            c.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.2g}'))
            c.ax.tick_params(labelsize=5.2, length=0.6, pad=0.4)
            c.outline.set_linewidth(0.3)
            c.minorticks_off()
            c.ax.set_title(unit, fontsize=5.3, pad=2)
            f._bars += 1
            support.append(dict(page=page + 1, field=field, year=year, n=n, missing=a._support_missing_count, scale_length_m=a._scale_bar_length_m))
    annual = v[v.year.isin(years)].groupby('year').agg(observed=('observed', 'mean'), predicted=('predicted', 'mean'), error=('signed_error', 'mean'), q25=('signed_error', lambda a: a.quantile(0.25)), q75=('signed_error', lambda a: a.quantile(0.75))).reset_index()
    a = ax(f, 15, 151, 40, 23, 'Annual mean burden', 'All native tract-year observed and held-prediction means')
    a.plot(annual.year, annual.observed, c=BLUE, marker='o', ms=2, lw=1, label='Observed')
    a.plot(annual.year, annual.predicted, c=RED, marker='D', ms=2, lw=1, label='Predicted')
    a.set(xticks=[years[0], years[2], years[-1]], xticklabels=[str(x)[2:] for x in [years[0], years[2], years[-1]]], xlabel='Year', ylabel='Burden (%)')
    a.legend(loc='upper left', fontsize=5.5, frameon=False, ncol=2, handlelength=1)
    a = ax(f, 75, 151, 38, 23, 'Annual signed error', 'All native-tract signed-error means and empirical IQRs')
    a.fill_between(annual.year, annual.q25, annual.q75, fc='#B5C8DC', alpha=0.35, lw=0)
    gradient_line(a, annual.year, annual.error, signed, lw=1.1)
    a.scatter(annual.year, annual.error, c=annual.error, cmap=DIV, norm=signed, s=9, ec='white', lw=0.3)
    zero(a, 'y')
    a.set(xticks=[years[0], years[2], years[-1]], xticklabels=[str(x)[2:] for x in [years[0], years[2], years[-1]]], xlabel='Year', ylabel='Error (pp)')
    a.legend([Line2D([], [], c='#333', lw=1), Patch(fc='#B5C8DC', alpha=0.35)], ['Mean', 'Middle50%'], loc='upper left', fontsize=5.5, ncol=2, frameon=False, handlelength=0.8)
    a = ax(f, 134, 151, 37, 23, 'Complete error distribution', 'Native absolute-error ECDFs for all five displayed years, no tail exclusion')
    yn = Normalize(years[0], years[-1])
    for year in years:
        z = np.sort(v.loc[v.year.eq(year), 'absolute_error'].to_numpy())
        a.plot(z, np.arange(1, len(z) + 1) / len(z), c=DIV(yn(year)), lw=0.9, label=str(year)[2:])
    sym(a, threshold=0.2, ticks=[0, 1, 5, 20])
    a.set(xlim=(0, errorbound * 1.02), ylim=(0, 1.02), xlabel='|Error| (pp)', ylabel='Cumulative fraction')
    a.legend(ncol=3, loc='lower right', frameon=False, fontsize=5.3, handlelength=0.8, columnspacing=0.5)
    stem = 'Annual_Spatial_' + str(years[0]) + '_' + str(years[-1])
    caption = 'New eight-domain mental-health prediction and error geography for' + str(years[0]) + '–' + str(years[-1]) + '. Twenty maps show observed burden, held-model prediction, signed error and absolute error by year. Each native tract-year prediction is the equal-direction mean of the three-seed ensembles in which that row was held; observed burden is unchanged. Observed and predicted maps share a complete common scale. Signed and absolute errors retain all values and use symmetric-logarithmic colour mappings, linear within0.2percentage point. All maps retain independent colourbars,native-vintage geometry,0–10km scales and explicit unavailable-support hatching. Lower panels show annual burden means, signed-error means with empirical interquartile ranges,and complete annual absolute-error cumulative distributions. Interquartile ranges describe spatial variation,not confidence intervals. No cross-vintage boundary transfer or value interpolation is used.'
    save(f, OUT, stem, caption, pins, eight_domain_predictions=True, pooled_held_instances=42840, unique_tract_years=8440, data_axes=23, display_years=years, common_burden_range=[lo, hi], full_error_range=[-errorbound, errorbound], statistical_intervals='Empirical native-tract IQR', new_training=False)
table(OUT, 'Map_Support.csv', pd.DataFrame(support))
