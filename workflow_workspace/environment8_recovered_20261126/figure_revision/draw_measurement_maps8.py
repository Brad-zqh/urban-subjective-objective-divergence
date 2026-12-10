"""Eight source-supported dimensions, three dates, explicit native no-data."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
import sys
OUT = ROOT / 'figures/measurement_atlases'
OUT.mkdir(parents=True, exist_ok=True)
p = ROOT / 'source_data/measurement/Unique_TractYear_Measurements.csv.gz'
pins = {str(p): sha(p)}
u = pd.read_csv(p, dtype={'tract_geoid_native': 'string'})
meta = u[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']].drop_duplicates(['numeric_row', 'year'])
assert len(meta) == 8440
wide = u.pivot(index=['numeric_row', 'year'], columns='dimension_code', values=['raw_o', 'raw_s', 'raw_d'])
wide.columns = ['_'.join(c) for c in wide.columns]
values = meta.merge(wide.reset_index(), on=['numeric_row', 'year'], validate='one_to_one')
values['tract_id'] = values.tract_geoid_native.str.zfill(11)
values['tract'] = values.tract_id
parts = geo_prepare(values, OUT)
support = []
for (field, title, stem) in [('raw_o', 'Objective environment', 'Objective_Environment24'), ('raw_s', 'Platform perception', 'Subjective_Perception24'), ('raw_d', 'Perception discrepancy', 'Perception_Discrepancy24')]:
    if len(sys.argv) > 1 and field != sys.argv[1]:
        continue
    f = fig(225)
    f._target_height_mm = 225
    f._letter_offset_mm = 0.5
    norm = Normalize(0, 1) if field != 'raw_d' else SymLogNorm(linthresh=0.05, linscale=0.8, vmin=-1, vmax=1)
    for (i, (dim, name)) in enumerate(zip(DIM, FULLNAMES)):
        (block, col) = divmod(i, 4)
        f.text((25 + 43 * col) / 180, 1 - (6 + 108 * block) / 225, name.replace('Regional traffic conditions', 'Regional traffic\nconditions').replace('Activity opportunity', 'Activity\nopportunity'), fontsize=6.3, ha='center', va='center', linespacing=1.05)
        for (row, year) in enumerate([2014, 2018, 2023]):
            x = 13 + 43 * col
            y = 14 + 108 * block + 33 * row
            a = ax(f, x, y, 25, 27, str(year), f'{title}, {name}, {year}; all native tract-years with finite component support')
            a.set_title(str(year), loc='left', fontsize=6, pad=1)
            count = geo_draw(f, a, values, field + '_' + dim, norm, parts, year)
            c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.07, 0, 0.045, 1]))
            c.set_ticks([0, 0.5, 1] if field != 'raw_d' else [-1, -0.25, 0, 0.25, 1])
            c.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
            c.ax.tick_params(labelsize=5.3, length=0.6, pad=0.5)
            c.outline.set_linewidth(0.3)
            c.minorticks_off()
            c.ax.set_title('Rank' if field != 'raw_d' else 'Gap', fontsize=5.5, pad=2)
            f._bars += 1
            support.append(dict(field=field, dimension_code=dim, year=year, finite=count, missing=a._support_missing_count, scale_length_m=a._scale_bar_length_m))
    f.legend([Patch(fc='#D3D7DC', ec='#7D8792', hatch='////', lw=0.2), Patch(fc='#F3F3EF')], ['Unavailable measurement', 'Outside health sample'], ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(0.53, 1 - 220 / 225), fontsize=5.5, borderaxespad=0)
    caption = title + ' across all eight dimensions in2014,2018and2023. Native-year boundaries, independent colourbars,0–10km scales and explicit missing-support hatching are retained. Values are native tract-year medians of direction-specific fitting-reference measurements. Each component retains its own observed support; no all-eight complete-case restriction or spatial interpolation is applied. Perception discrepancy is computed within each paired record before aggregation. Ranks range from0(less adverse)to1(more adverse); signed gaps retain the full−1to1range with a symmetric-logarithmic colour display, linear within±0.05. Heat is a surface-temperature proxy and traffic a regional inverse-speed proxy.'
    save(f, OUT, stem, caption, pins, all_eight_dimensions=True, map_years=[2014, 2018, 2023], field=field, explicit_missing=True, no_imputation=True, new_model_fits=0)
existing = pd.read_csv(OUT / 'Map_Support.csv') if (OUT / 'Map_Support.csv').exists() else pd.DataFrame()
current = pd.DataFrame(support)
if len(sys.argv) > 1 and (not existing.empty):
    current = pd.concat([existing[~existing.field.isin(current.field.unique())], current], ignore_index=True)
table(OUT, 'Map_Support.csv', current)
