"""Three geographic snapshots beside a same-height full annual distribution."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import sys
sys.path.append(_release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126/figure_revision'))
from editorial_common import *
from map_norms import relative_norm
BASE = RUN / 'postprocess/aggregate/source_data'
paths = [BASE / 'local_tract_year_long.csv', BASE / 'tract_year_metadata.csv']
pins = {str(p): sha(p) for p in paths}
local = pd.read_csv(paths[0])
meta = pd.read_csv(paths[1], dtype={'tract_geoid_native': 'string'})
assert len(local) == 67520 and local.dimension_code.nunique() == 8
assert local.fixed_D.notna().equals(local.supported)
local['coefficient'] = local['fixed_D']
vals = local.pivot(index=['numeric_row', 'year'], columns='dimension_code', values='coefficient').reset_index().merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='one_to_one')
vals['tract_id'] = vals.tract_geoid_native.astype('string').str.zfill(11)
vals['tract'] = vals.tract_id
OUT = ROOT / 'figures/interpretation_spatial'
OUT.mkdir(parents=True, exist_ok=True)
parts = geo_prepare(vals, OUT)
allmaps = []
scales = {}
summaries = []
for (page, dims) in enumerate([DIM[:4], DIM[4:]], 1):
    f = fig(187)
    f._target_height_mm = 187
    f._letter_offset_mm = 1.2
    f._quiet_missing = True
    f._matched_height_axes = []
    counts = []
    descriptions = []
    for (row, dim) in enumerate(dims):
        y = 12 + 43 * row
        name = DN[DIM.index(dim)]
        q = local[local.dimension_code.eq(dim)]
        v = q.loc[q.supported, 'coefficient'].to_numpy()
        norm = relative_norm(v)
        median = float(np.median(v))
        negative = float((v < 0).mean() * 100)
        scales[dim] = norm.receipt()
        f.text(12 / 180, 1 - (y - 7) / 187, name, fontsize=6.4, va='top')
        descriptions.append(f'{name}: median {median:+.4f} pp; {negative:.1f}% negative')
        first = None
        for (col, year) in enumerate([2014, 2019, 2023]):
            a = ax(f, 12 + 35 * col, y, 22, 31, str(year), f'{name}: local regression coefficient on native {year} tracts')
            n = geo_draw(f, a, vals, dim, norm, parts, year)
            a.set_anchor('N')
            if first is None:
                first = a
            c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.05, 0, 0.045, 1]))
            c.set_ticks([norm.vmin, median, norm.vmax])
            c.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.2g}'))
            c.ax.tick_params(labelsize=5.2, length=0.6, pad=0.4)
            c.outline.set_linewidth(0.3)
            c.minorticks_off()
            f._bars += 1
            counts.append(dict(dimension=dim, year=year, finite=n, missing=a._support_missing_count, scale_length_m=a._scale_bar_length_m))
        a = ax(f, 124, y, 46, 31, '', f'{name}: complete annual local-coefficient distributions, 2014–2023')
        for (k, year) in enumerate(range(2014, 2024)):
            z = q.loc[q.year.eq(year) & q.supported, 'coefficient']
            ridge(a, z, k, norm, bw=0.22, width=0.76)
            summaries.append(dict(dimension_code=dim, year=year, n=len(z), median=z.median(), q25=z.quantile(0.25), q75=z.quantile(0.75)))
        a.axvline(median, c='#77828A', lw=0.5, ls=':')
        a.axvline(0, c='#38434C', lw=0.45)
        a.set(xlim=(min(0, float(v.min()) * 1.05), max(0, float(v.max()) * 1.05)), ylim=(-0.15, 9.95), yticks=range(10), yticklabels=[str(y) for y in range(2014, 2024)], xlabel='Coefficient (pp per 0.1 rank)', ylabel='Year')
        a.tick_params(labelsize=5.2, pad=0.4)
        a.xaxis.set_major_locator(MaxNLocator(3))
        f._matched_height_axes.append((first, a))
    stem = 'Local_Coefficients_' + ('A16' if page == 1 else 'B16')
    caption = 'Local regression coefficients vary across neighbourhoods and years in ' + ', '.join((DN[DIM.index(d)] for d in dims)) + '. Each row shows native maps for 2014, 2019 and 2023 and a same-height distribution panel for every year from 2014 to 2023. Values are the final perception-gap regression coefficients recorded at each observed tract–year, converted to percentage points per 0.1 raw gap rank. Three-seed means are summarized by the median across held directions for each tract–year. The mapped coefficient describes the local linear term; total input sensitivities, which also include changes in the inferred coefficients, are analysed separately. Map and ridge colours show lower to higher coefficients within each dimension, with white at the full-period median and identical full-range colour anchors across years. Markers and bars indicate medians and empirical interquartile ranges. Grey background retains unsupported locations. Maps retain native boundaries, geographic degree ticks and 0–10 km scales. ' + '; '.join(descriptions) + '.'
    save(f, OUT, stem, caption, pins, data_axes=16, mapcounts=counts, colour_references={d: scales[d] for d in dims}, matched_map_distribution_height=True, annual_distribution_years=list(range(2014, 2024)), raw_values_unchanged=True, new_model_fits=0, quantity='final local regression coefficient, 0.1 beta_D / fitting rank scale', source_field='fixed_D', coefficient_not_full_derivative=True)
    allmaps.extend(counts)
table(OUT, 'Displayed_Annual_Distributions.csv', pd.DataFrame(summaries))
table(OUT, 'Displayed_Map_AllYears.csv.gz', vals)
js(OUT / 'SPATIAL_FAMILY_COMPLETENESS.json', dict(dimensions=DIM, plates=2, maps=allmaps, annual_distributions=80, source_rows=67520, statistical_panels=32, new_model_fits=0, new_imputation=0, source_field='fixed_D', coefficient_not_full_derivative=True))
