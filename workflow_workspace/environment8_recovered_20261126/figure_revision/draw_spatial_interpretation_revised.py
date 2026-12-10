"""Compact local heterogeneity maps with explicit pooled-median colour references."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from map_norms import relative_norm
BASE = RUN / 'postprocess/aggregate/source_data'
paths = [BASE / 'local_tract_year_long.csv', BASE / 'tract_year_metadata.csv']
pins = {str(p): sha(p) for p in paths}
local = pd.read_csv(paths[0])
meta = pd.read_csv(paths[1], dtype={'tract_geoid_native': 'string'})
assert len(local) == 67520 and local.dimension_code.nunique() == 8
vals = local.pivot(index=['numeric_row', 'year'], columns='dimension_code', values='sensitivity').reset_index().merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='one_to_one')
vals['tract_id'] = vals.tract_geoid_native.astype('string').str.zfill(11)
vals['tract'] = vals.tract_id
OUT = ROOT / 'figures/interpretation_spatial'
OUT.mkdir(parents=True, exist_ok=True)
parts = geo_prepare(vals, OUT)
allmaps = []
dispersion = []
scales = {}
for (page, dims) in enumerate([DIM[:4], DIM[4:]], 1):
    f = fig(200)
    f._target_height_mm = 200
    f._letter_offset_mm = 1.7
    f._quiet_missing = True
    counts = []
    for (row, dim) in enumerate(dims):
        y = 12 + 45 * row
        name = DN[DIM.index(dim)]
        q = local[local.dimension_code.eq(dim)]
        v = q.loc[q.supported, 'sensitivity'].to_numpy()
        norm = relative_norm(v)
        median = float(np.median(v))
        negative = float((v < 0).mean() * 100)
        scales[dim] = norm.receipt()
        f.text(12 / 180, 1 - (y - 8) / 200, f'{name}  ·  median {median:+.3f} pp  ·  negative {negative:.1f}%', fontsize=6.2, va='top')
        for (col, year) in enumerate([2014, 2019, 2023]):
            a = ax(f, 12 + 35 * col, y, 22, 31, str(year), f'{name}: model sensitivity on native{year}tracts')
            a.set_title(str(year), loc='left', fontsize=6, pad=1)
            n = geo_draw(f, a, vals, dim, norm, parts, year)
            a.set_anchor('N')
            c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.05, 0, 0.045, 1]))
            c.set_ticks([norm.vmin, median, norm.vmax])
            c.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.2g}'))
            c.ax.tick_params(labelsize=5.2, length=0.6, pad=0.4)
            c.outline.set_linewidth(0.3)
            c.minorticks_off()
            f._bars += 1
            counts.append(dict(dimension=dim, year=year, finite=n, missing=a._support_missing_count, scale_length_m=a._scale_bar_length_m))
        rows = []
        for (year, g) in q.groupby('year'):
            z = g.loc[g.supported, 'sensitivity']
            p = np.quantile(z, [0.25, 0.5, 0.75])
            rows.append(dict(year=int(year), q25=p[0], median=p[1], q75=p[2], iqr=p[2] - p[0], supported=len(z), missing=int((~g.supported).sum()), dimension_code=dim))
        ss = pd.DataFrame(rows)
        dispersion.extend(rows)
        yearnorm = Normalize(2014, 2023)
        a = ax(f, 124, y, 46, 13, 'Spatial dispersion', f'{name}: spatial IQR of local sensitivity in each year')
        a.set_title('Spatial dispersion', loc='left', fontsize=5.8, pad=1)
        gradient_line(a, ss.year, ss.iqr, yearnorm, by='x', lw=1.15)
        a.scatter(ss.year, ss.iqr, c=ss.year, cmap=DIV, norm=yearnorm, s=8, ec='white', lw=0.2)
        a.set(xlim=(2013.6, 2023.4), xticks=[2014, 2019, 2023], xlabel='Year', ylabel='IQR (pp)')
        a.tick_params(labelsize=5.2, pad=0.4)
        a.yaxis.set_major_locator(MaxNLocator(2))
        a = ax(f, 124, y + 25, 46, 13, 'Local sensitivity distributions', f'{name}: full sensitivity distributions in2014,2019and2023')
        a.set_title('Local sensitivity distributions', loc='left', fontsize=5.8, pad=1)
        for (k, year) in enumerate([2014, 2019, 2023]):
            ridge(a, q.loc[q.year.eq(year) & q.supported, 'sensitivity'], k, norm, bw=0.22, width=0.72)
        a.axvline(median, c='#77828A', lw=0.5, ls=':')
        a.axvline(0, c='#38434C', lw=0.45)
        a.set(xlim=(float(v.min()) * 1.05 if v.min() < 0 else 0, float(v.max()) * 1.05 if v.max() > 0 else 0), ylim=(-0.15, 2.9), yticks=[0, 1, 2], yticklabels=['2014', '2019', '2023'], xlabel='Sensitivity (pp)', ylabel='Year')
        a.tick_params(labelsize=5.2, pad=0.4)
        a.xaxis.set_major_locator(MaxNLocator(3))
    f.text(0.055, 0.022, 'Colour: lower to higher sensitivity within each dimension; centre = full-period median.', fontsize=5.7)
    f.text(0.055, 0.008, 'Units: percentage points per 0.1 perception-gap rank. Unavailable measurements remain background.', fontsize=5.5)
    stem = 'Interpretation_Spatial_' + ('A20' if page == 1 else 'B20')
    caption = 'Spatial heterogeneity in ' + ', '.join((DN[DIM.index(d)] for d in dims)) + '. Three maps per dimension show2014,2019and2023. Colour describes lower-to-higher sensitivity relative to the dimension’s full-period median, with the same full-range quantile anchors across dates; colourbar numbers remain in original sensitivity units. The raw median and negative-value proportion are shown beside each dimension. The right panels show annual spatial interquartile range and complete local sensitivity distributions. Grey background retains the city footprint. Geographic coordinates and0–10km scales accompany every map. Measurement coverage and the full raw sensitivity values are reported in Source Data.'
    save(f, OUT, stem, caption, pins, data_axes=20, mapcounts=counts, colour_references={d: scales[d] for d in dims}, map_missing_overlay=False, raw_values_unchanged=True, all_eight_dimensions_across_two_plates=True)
    allmaps.extend(counts)
table(OUT, 'Annual_Spatial_Dispersion.csv', pd.DataFrame(dispersion))
table(OUT, 'Displayed_Map_AllYears.csv.gz', vals)
js(OUT / 'SPATIAL_FAMILY_COMPLETENESS.json', dict(dimensions=DIM, plates=2, maps=allmaps, all24maps=True, all_source_rows=67520, statistical_panels=40, colour_semantics='Lower to higher within-dimension sensitivity; centre pooled median', new_model_fits=0, new_imputation=0))
