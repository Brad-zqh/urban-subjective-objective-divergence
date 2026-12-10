"""Twenty-four real axes: paired ranks, signed gaps and temporal distributions."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from matplotlib.colors import LogNorm
from scipy.stats import gaussian_kde
OUT = ROOT / 'figures/measurement'
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 'source_data/measurement'
paths = [DATA / 'Paired_Direction_Instances.parquet', DATA / 'Unique_TractYear_Measurements.csv.gz', DATA / 'Annual_Discrepancy.csv']
pins = {str(p): sha(p) for p in paths}
raw = pd.read_parquet(paths[0])
unique = pd.read_csv(paths[1])
annual = pd.read_csv(paths[2])
assert len(raw) == 342720
f = fig(225)
f._target_height_mm = 225
hexes = []
support = []
d_norm = SymLogNorm(linthresh=0.05, linscale=0.8, vmin=-1, vmax=1)
yearnorm = Normalize(2014, 2023)
annual_bound = float(np.ceil(annual['median'].abs().max() * 100) / 100)
annualnorm = SymLogNorm(linthresh=0.005, linscale=0.8, vmin=-annual_bound, vmax=annual_bound)

def vertical_guide(a, norm, title, ticks):
    c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.04, 0, 0.055, 1]))
    c.set_ticks(ticks)
    c.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    c.ax.tick_params(labelsize=5.3, length=0.6, pad=0.5)
    c.outline.set_linewidth(0.3)
    c.minorticks_off()
    c.ax.set_title(title, fontsize=5.5, pad=2)
    f._bars += 1
    return c
for (i, (dim, name)) in enumerate(zip(DIM, FULLNAMES)):
    (block, col) = divmod(i, 4)
    x = 12 + 43 * col
    top = 12 + 106 * block
    z = raw[raw.dimension_code.eq(dim) & raw.supported]
    u = unique[unique.dimension_code.eq(dim) & unique.supported]
    q = annual[annual.dimension_code.eq(dim)].sort_values('year')
    title = name.replace(' / ', ' /\n') if dim in ['D2', 'D4'] else name.replace('Regional traffic conditions', 'Regional traffic\nconditions')
    a = ax(f, x, top, 26, 26, title, 'Paired objective and subjective fitting-reference ranks; all held-direction instances')
    a.set_title(title, loc='left', fontsize=6.1, pad=2)
    h = a.hexbin(z.raw_o, z.raw_s, gridsize=25, mincnt=1, extent=(0, 1, 0, 1), cmap=DIV, linewidths=0, rasterized=True)
    a.plot([0, 1], [0, 1], ls='--', c='#59616B', lw=0.5)
    a.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlabel='Objective rank', ylabel='Perception rank')
    a.set_box_aspect(1)
    hexes.append((a, h))
    a.text(0.04, 0.96, f'n={len(z):,}', transform=a.transAxes, va='top', fontsize=5.6, bbox=dict(fc='white', ec='none', pad=0.2, alpha=0.85))
    a = ax(f, x, top + 43, 26, 17, 'Perception discrepancy', 'All paired native tract-year discrepancy values; median and empirical IQR')
    vals = u.raw_d.to_numpy()
    xx = np.linspace(-1, 1, 512)
    yy = gaussian_kde(vals, bw_method=0.22)(xx)
    gradient_line(a, xx, yy, d_norm, by='x', lw=1.2)
    verts = [[(xx[k], 0), (xx[k + 1], 0), (xx[k + 1], yy[k + 1]), (xx[k], yy[k])] for k in range(len(xx) - 1)]
    pc = PolyCollection(verts, cmap=DIV, norm=d_norm, alpha=0.32, lw=0)
    pc.set_array((xx[:-1] + xx[1:]) / 2)
    a.add_collection(pc)
    quant = np.quantile(vals, [0.25, 0.5, 0.75])
    a.plot(quant[[0, 2]], [0, 0], c='#20252B', lw=1.5)
    a.scatter(quant[1], 0, s=10, fc='white', ec='#20252B', lw=0.4, zorder=4)
    zero(a)
    a.set(xlim=(-1, 1), ylim=(0, yy.max() * 1.1), xticks=[-1, 0, 1], yticks=[], xlabel='Perception–objective gap')
    vertical_guide(a, d_norm, 'Gap', [-1, 0, 1])
    a = ax(f, x, top + 75, 26, 15, 'Annual discrepancy', 'Direction-instance annual discrepancy median with observed interquartile range')
    a.fill_between(q.year, q.q25, q.q75, color='#BECFE4', alpha=0.38, lw=0)
    gradient_line(a, q.year, q['median'], annualnorm, by='y', lw=1.2)
    a.scatter(q.year, q['median'], c=q['median'], cmap=DIV, norm=annualnorm, s=8, ec='white', lw=0.25)
    zero(a, 'y')
    lim = max(0.05, float(np.abs(q[['q25', 'q75']]).to_numpy().max()) * 1.12)
    a.set(xlim=(2013.6, 2023.4), ylim=(-lim, lim), xticks=[2014, 2018, 2023], xticklabels=['14', '18', '23'], xlabel='Year', ylabel='Rank gap')
    vertical_guide(a, annualnorm, 'Median', [-annual_bound, 0, annual_bound])
    support.append(dict(dimension=dim, held_direction_pairs=len(z), native_pairs=len(u), density_bandwidth=0.22, discrepancy_q25=quant[0], discrepancy_median=quant[1], discrepancy_q75=quant[2]))
maxcount = max((float(h.get_array().max()) for (_, h) in hexes))
countnorm = LogNorm(1, maxcount)
for (a, h) in hexes:
    h.set_norm(countnorm)
    bar = vertical_guide(a, countnorm, 'Count', [1, 10, 100, 1000] if maxcount >= 1000 else [1, 10, 100])
table(OUT, 'Eight_Domain_Measurement_Support.csv', pd.DataFrame(support))
caption = 'Eight environmental dimensions: paired measurements, perception discrepancies and annual variation. Within each four-column block, the rows show objective versus platform-perception ranks, the complete native tract-year discrepancy distribution, and annual discrepancy medians with empirical interquartile ranges. All supported held-direction observations enter the density panels. Native values are median summaries across overlapping directions; discrepancy is calculated before aggregation. Higher ranks indicate more adverse conditions. Positive discrepancy denotes more adverse perception than measured objective conditions. Each panel has its own colour guide; comparable panels use fixed mappings. The discrepancy distributions use a signed symmetric logarithmic display, linear within ±0.05 and retaining the full −1 to 1 range. Annual medians use their separate common colour range, shown beside each panel, with a linear interval of ±0.005. Bands describe observed variation, not confidence intervals. Missing records remain in source data and do not enter densities as zeros. Heat is a satellite surface-temperature proxy; traffic is a regional inverse-speed proxy.'
save(f, OUT, 'Measurement_Eight_Domains24', caption, pins, all_eight_dimensions=True, raw_records=len(raw), data_axes=24, per_dimension_support=support, colour_encoding='Fixed0–1ranks;logarithmic counts;signed discrepancy symlog0.05', outer_targets_opened=False)
