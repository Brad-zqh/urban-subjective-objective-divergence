"""Larger native maps, explicit missing support and signed profiles; no fitted model work."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
BASE = RUN / 'postprocess/aggregate/source_data'
paths = [BASE / 'local_tract_year_long.csv', BASE / 'tract_year_metadata.csv']
local = pd.read_csv(paths[0])
meta = pd.read_csv(paths[1], dtype={'tract_geoid_native': 'string'})
assert len(local) == 67520 and local.dimension_code.nunique() == 8
assert local.loc[~local.supported, 'sensitivity'].isna().all()
pins = {str(p): sha(p) for p in paths}
OUT = ROOT / 'figures/interpretation_spatial'
OUT.mkdir(parents=True, exist_ok=True)
vals = local.pivot(index=['numeric_row', 'year'], columns='dimension_code', values='sensitivity').reset_index().merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='one_to_one')
vals['tract_id'] = vals.tract_geoid_native.astype('string').str.zfill(11)
vals['tract'] = vals.tract_id
parts = geo_prepare(vals, OUT)
limit = float(local.loc[local.supported, 'sensitivity'].abs().max())
norm = SymLogNorm(linthresh=0.005, linscale=0.8, vmin=-limit, vmax=limit)
names = local.groupby('dimension_code').dimension.first().to_dict()
all_sign = []
all_density = []
all_maps = []
for (page, dims) in enumerate([DIM[:4], DIM[4:]], 1):
    f = fig(225)
    f._target_height_mm = 225
    f._letter_offset_mm = 2.8
    counts = []
    for (row, dim) in enumerate(dims):
        y = 12 + 52 * row
        name = names[dim]
        f.text(12 / 180, 1 - (y - 8) / 225, name, fontsize=6.6, va='top')
        for (col, yr) in enumerate([2014, 2019, 2023]):
            a = ax(f, 12 + 35 * col, y, 26, 36, str(yr), f'{name}: full native{yr}tract geometry, all signed gradients and explicit unsupported polygons')
            a.set_title(str(yr), loc='left', fontsize=6, pad=1)
            n = geo_draw(f, a, vals, dim, norm, parts, yr)
            a.set_anchor('N')
            bar = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.035, 0, 0.035, 1]))
            bar.set_ticks([-limit, 0, limit])
            bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.2g}'))
            bar.ax.tick_params(labelsize=5.2, length=0.7, pad=0.5)
            bar.outline.set_linewidth(0.3)
            bar.minorticks_off()
            f._bars += 1
            counts.append(dict(dimension=dim, year=yr, finite=n, total=len(parts[0][yr]), missing=a._support_missing_count, scale_length_m=a._scale_bar_length_m))
        q = local[local.dimension_code.eq(dim)]
        rows = []
        for (yr, g) in q.groupby('year'):
            supported = g.supported
            v = g.loc[supported, 'sensitivity']
            counts0 = dict(year=int(yr), total=len(g), supported=int(supported.sum()), missing=int((~supported).sum()), negative=int((v < 0).sum()), zero=int((v == 0).sum()), positive=int((v > 0).sum()))
            assert counts0['negative'] + counts0['zero'] + counts0['positive'] + counts0['missing'] == len(g)
            rows.append(counts0)
        ss = pd.DataFrame(rows)
        ss['dimension_code'] = dim
        all_sign.append(ss)
        a = ax(f, 135, y + 1, 35, 18, 'Sign and missing support', f'{name}: exact negative,positive,zero and missing counts divided by all native sample tracts/year')
        a.set_title('Sign and missing support', loc='left', fontsize=6, pad=1)
        for (field, c, style) in [('negative', BLUE, '-'), ('positive', RED, '-'), ('missing', '#7D8792', '--')]:
            a.plot(ss.year, ss[field] / ss.total * 100, c=c, ls=style, lw=1, marker='o', ms=1.8)
        if ss.zero.gt(0).any():
            a.plot(ss.year, ss.zero / ss.total * 100, c='#313A43', ls=':', lw=0.8)
        a.set(xlim=(2013.6, 2023.4), ylim=(0, 100), xticks=[2014, 2019, 2023], xticklabels=['14', '19', '23'], yticks=[0, 50, 100], ylabel='All tracts (%)')
        a.tick_params(pad=0.4)
        a = ax(f, 135, y + 28, 35, 18, 'Signed annual distributions', f'{name}: complete supported native2014,2019,2023gradient samples; original KDE bandwidth.22 and all tails')
        a.set_title('Signed annual distributions', loc='left', fontsize=6, pad=1)
        for (k, yr) in enumerate([2014, 2019, 2023]):
            all_density.append(dict(dimension=dim, year=yr, **ridge(a, q.loc[q.year.eq(yr) & q.supported, 'sensitivity'], k, norm, bw=0.22, width=0.72)))
        zero(a)
        sym(a, threshold=0.005, ticks=[-0.1, 0, 0.1])
        a.set(xlim=(-limit * 1.03, limit * 1.03), ylim=(-0.1, 3), yticks=[0, 1, 2], yticklabels=['2014', '2019', '2023'])
        if row == 3:
            a.set_xlabel('Health sensitivity (pp)')
    f.legend([Line2D([], [], c=BLUE, lw=1), Line2D([], [], c=RED, lw=1), Line2D([], [], c='#7D8792', ls='--', lw=1), Patch(fc='#D3D7DC', ec='#7D8792', hatch='////'), Patch(fc='#D4D7DA')], ['Negative', 'Positive', 'Missing support', 'No paired support', 'Outside evaluated sample'], ncol=5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1 - 220 / 225), fontsize=5.4, borderaxespad=0, columnspacing=0.9, handlelength=1.2)
    assert len(f._roles) == 20
    stem = 'Interpretation_Spatial_' + ('A20' if page == 1 else 'B20')
    caption = 'Spatial, signed and support heterogeneity of ' + ', '.join((names[d] for d in dims)) + '. Each dimension has three larger native-boundary maps for2014,2019and2023, followed by annual sign/support trajectories and three annual local-gradient distributions. All maps and densities share the full symmetric signed-log gradient scale in percentage points per10perception-discrepancy rank points, linear within ±0.005; every map retains an independent bar. Gray context is land outside the evaluated health sample; diagonal hatching is a model-sample tract lacking paired objective–perception measurements. Native2010tract boundaries are retained through2021and native2020boundaries in2022–2023; values are not transferred between vintages. Scale bars show0and10km in EPSG:26916. Sign and missing percentages use all native sample tracts in the year as denominator, with exact zero counts retained in Source Data. Density samples retain every supported value, median, IQR and tail, with original bandwidth0.22. All24maps across the paired plates retain each of the eight dimensions and its own paired support. New eight-domain model gradients are displayed; no value filling or boundary transfer is applied.'
    save(f, OUT, stem, caption, pins, archetype='Three environmental rows with three native maps and two distinct support/distribution summaries', mapcounts=counts, all_eight_dimensions_across_two_plates=True, gradient_norm=[-limit, limit], scale_length_m=10000, missing_values_rendered=True, sign_denominator='all native model-sample tracts per year', all_source_rows=67520, new_descriptive_fits=0)
    all_maps += counts
table(OUT, 'Annual_Sign_And_Missing_Counts.csv', pd.concat(all_sign))
table(OUT, 'Annual_Density_Support.csv', pd.DataFrame(all_density))
table(OUT, 'Displayed_Map_AllYears.csv.gz', vals)
js(OUT / 'SPATIAL_FAMILY_COMPLETENESS.json', dict(dimensions=DIM, plates=2, maps=all_maps, all24maps=True, all_source_rows=67520, statistical_panels=40, new_model_fits=0, new_imputation=0))
