"""All ten annual values, all dose distributions, nine physical-dose maps."""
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
OUT = ROOT / 'figures/planning_supplement'
OUT.mkdir(parents=True, exist_ok=True)
paths = [D / 'Unique_TractYear_Projections.parquet', D / 'TractYear_Metadata.csv']
pins = {str(p): sha(p) for p in paths}
unit = pd.read_parquet(paths[0])
meta = pd.read_csv(paths[1], dtype={'tract_geoid_native': 'string'})
valid = unit[unit.supported]
actions = ['trees', 'depave', 'footways']
titles = ['Canopy expansion', 'De-paving + pocket green', 'Footway provision']
scales = [1, 100, 1000]
f = fig(210)
f._target_height_mm = 210
f._letter_offset_mm = 1.5
masked = unit.copy()
masked.loc[~masked.supported, 'change'] = np.nan
masked['map_field'] = masked.action + '_' + masked.dose.map(str)
wide = masked.pivot(index=['numeric_row', 'year'], columns='map_field', values='change').reset_index()
base = meta.merge(wide, on=['numeric_row', 'year'], validate='one_to_one')
base['tract_id'] = base.tract_geoid_native.astype('string').str.zfill(11)
base['tract'] = base.tract_id
parts = geo_prepare(base, OUT)
mil = FuncFormatter(lambda v, _: f'{v * 1000:.3g}')
years = Normalize(2014, 2023)
for (col, (action, title, scale)) in enumerate(zip(actions, titles, scales)):
    x = 18 + 56 * col
    doses = sorted(valid.loc[valid.action.eq(action), 'dose'].unique())
    lim = float(valid.loc[valid.action.eq(action), 'change'].abs().max())
    norm = SymLogNorm(linthresh=0.0001, linscale=0.7, vmin=-lim, vmax=lim)
    a = ax(f, x, 11, 36, 21, title + ' · annual', title + ': all10annual means and empirical interquartile ranges')
    z = valid[valid.action.eq(action) & valid.dose.eq(doses[-1])].groupby('year').change.agg(mean='mean', q25=lambda v: v.quantile(0.25), q75=lambda v: v.quantile(0.75)).reset_index()
    gradient_band(a, z.year, z.q25, z.q75, z.year, years, 0.2)
    gradient_line(a, z.year, z['mean'], years, by='x')
    a.scatter(z.year, z['mean'], c=z.year, cmap=DIV, norm=years, s=9, ec='white', lw=0.2)
    a.set(xticks=[2014, 2019, 2023], xticklabels=['14', '19', '23'], xlabel='Year', ylabel='Burden change')
    a.yaxis.set_major_formatter(mil)
    zero(a, 'y')
    a.legend([Line2D([], [], c='#333333'), Patch(fc='#AABCD0', alpha=0.3)], ['Mean', 'Middle50%'], fontsize=5.5, frameon=False, loc='upper right')
    a = ax(f, x, 53, 36, 22, 'Dose distributions', title + ': complete supported tract-year distribution at all3doses')
    for (j, dose) in enumerate(doses):
        ridge(a, valid.loc[valid.action.eq(action) & valid.dose.eq(dose), 'change'], j, norm, bw=0.19)
    sym(a, threshold=0.001, ticks=[-0.01, 0, 0.01])
    a.xaxis.set_major_formatter(mil)
    a.set(xlim=(-lim * 1.03, lim * 1.03), ylim=(-0.1, 3), yticks=range(3), yticklabels=[f'{d * scale:g}' for d in doses], xlabel='Burden change', ylabel='Physical target')
    zero(a)
    for (row, dose) in enumerate(doses):
        z = unit[unit.action.eq(action) & unit.dose.eq(dose)].merge(meta, on=['numeric_row', 'year'], validate='one_to_one')
        z['tract_id'] = z.tract_geoid_native.astype('string').str.zfill(11)
        z['tract'] = z.tract_id
        z.loc[~z.supported, 'change'] = np.nan
        a = ax(f, x + 2, 98 + 35 * row, 27, 26, f'{title} · {dose * scale:g}', title + ':2023native geometry at physical dose' + str(dose))
        geo_draw(f, a, base, action + '_' + str(dose), norm, parts, 2023)
        bar = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.07, 0, 0.045, 1]))
        bar.set_ticks([-lim, 0, lim])
        bar.ax.yaxis.set_major_formatter(mil)
        bar.ax.tick_params(labelsize=5.5, length=0.6, pad=0.5)
        bar.outline.set_linewidth(0.3)
        bar.minorticks_off()
        f._bars += 1
f.text(0.04, 0.012, 'Burden changes use0.001percentage-point units. Blue map values indicate lower burden; red indicates higher burden.', fontsize=5.5)
caption = 'Complete annual and dose-specific planning responses. The first rows retain all ten annual means, empirical interquartile ranges and full local response distributions for every target. Nine maps show2023responses to all three physical doses of each measure. Map scales are independent; missing support remains hatched.'
save(f, OUT, 'Planning_Annual_Dose15', caption, pins, registered_doses=9, all_annual_values=30, all_dose_distributions=9, new_fits=0)
