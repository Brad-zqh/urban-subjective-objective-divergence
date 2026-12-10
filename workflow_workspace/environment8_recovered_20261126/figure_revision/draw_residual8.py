"""All300 new8 residual tests in20 native diagnostic panels."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from matplotlib.colors import LogNorm
P = RUN / 'manuscript_revision/residual/global_residual_moran.csv'
d = pd.read_csv(P)
assert len(d) == 300 and d.model.nunique() == 15 and d.permutations.eq(999).all()
OUT = ROOT / 'figures/residual'
OUT.mkdir(parents=True, exist_ok=True)
pins = {str(P): sha(P)}
LABEL = {'MM': 'Full MM', 'Ridge': 'Ridge', 'GTWR': 'GTWR', 'OLS': 'OLS', 'GWR': 'GWR', 'GNNWR': 'GNNWR', 'GTNNWR': 'GTNNWR', 'GCNNWR': 'GCNNWR', 'GTCNNWR': 'GTCNNWR', 'MM_no_GTGNN': 'No graph', 'MM_no_GTNNWR': 'No ST weighting', 'MM_no_D': 'No discrepancy', 'MM_no_video': 'No video', 'MM_video_coverage_only': 'Coverage only', 'MM_no_2020_fill': 'No 2020 fill'}
order = list(LABEL)
low = min(-0.04, float(d.moran_i.min()) - 0.03)
high = max(0.1, float(d.moran_i.max()) + 0.04)
f = fig(225)
f._target_height_mm = 225
for (i, model) in enumerate(order):
    (row, col) = divmod(i, 3)
    a = ax(f, 14 + 56 * col, 10 + 28 * row, 39, 17, LABEL[model], f'{model}: all ten native-year Queen and8NN residual Moran indices')
    for (weights, color, marker) in [('queen', BLUE, 'o'), ('knn8', RED, 's')]:
        z = d[d.model.eq(model) & d.weights.eq(weights)].sort_values('year')
        assert len(z) == 10
        a.plot(z.year, z.moran_i, c=color, marker=marker, ms=2, lw=0.9, label='Queen' if weights == 'queen' else '8NN')
    a.axhline(0, c='#888', lw=0.4, ls=':')
    a.set(xlim=(2013.6, 2023.4), ylim=(low, high), xticks=[2014, 2018, 2023], xticklabels=['14', '18', '23'])
    a.yaxis.set_major_locator(MaxNLocator(3))
    a.legend(loc='upper left', frameon=False, fontsize=5.2, ncol=2, handlelength=0.8, columnspacing=0.5)
    if col == 0:
        a.set_ylabel("Moran's I")
    if row == 4:
        a.set_xlabel('Year')
    else:
        a.tick_params(axis='x', labelbottom=False)
paired = d.pivot(index=['model', 'year'], columns='weights', values='moran_i').reset_index()
paired['difference'] = paired.queen - paired.knn8
assert len(paired) == 150
a = ax(f, 14, 157, 39, 23, 'Queen versus 8NN', 'All150 paired same-model/year native residual indices')
h = a.hexbin(paired.queen, paired.knn8, gridsize=17, mincnt=1, cmap=DIV, norm=LogNorm(1), lw=0, rasterized=True)
a.plot([low, high], [low, high], c='#333', ls='--', lw=0.5)
a.set(xlim=(low, high), ylim=(low, high), xlabel='Queen I', ylabel='8NN I')
c = f.colorbar(h, cax=a.inset_axes([1.035, 0, 0.04, 1]))
c.set_ticks([1, float(h.get_array().max())])
c.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
c.ax.tick_params(labelsize=5.3, length=0.6, pad=0.5)
c.outline.set_linewidth(0.3)
c.minorticks_off()
c.ax.set_title('Count', fontsize=5.5, pad=2)
f._bars += 1
for (i, weights) in enumerate(['queen', 'knn8']):
    a = ax(f, 70 + 56 * i, 157, 39, 23, ('Queen' if weights == 'queen' else '8NN') + ' · methods', 'All15method values per year; median and empirical interquartile range')
    for year in range(2014, 2024):
        vals = d.loc[d.year.eq(year) & d.weights.eq(weights), 'moran_i'].to_numpy()
        q = np.quantile(vals, [0.25, 0.5, 0.75])
        a.scatter(year + (np.arange(15) * 0.61803398875 % 1 - 0.5) * 0.35, vals, s=3, c=BLUE if weights == 'queen' else RED, alpha=0.4, lw=0)
        a.plot([year, year], q[[0, 2]], c='#333', lw=0.9)
        a.scatter(year, q[1], s=8, fc='white', ec='#333', lw=0.5, zorder=4)
    a.set(xlim=(2013.6, 2023.4), ylim=(low, high), xticks=[2014, 2018, 2023], xticklabels=['14', '18', '23'], xlabel='Year', ylabel="Moran's I")
a = ax(f, 14, 199, 65, 18, 'Queen −8NN contrast', 'Every same-model/year residual-weight contrast; annual median and observed IQR')
for year in range(2014, 2024):
    vals = paired.loc[paired.year.eq(year), 'difference'].to_numpy()
    q = np.quantile(vals, [0.25, 0.5, 0.75])
    a.scatter(year + (np.arange(15) * 0.61803398875 % 1 - 0.5) * 0.35, vals, s=4, c=BLUE, alpha=0.4, lw=0)
    a.plot([year, year], q[[0, 2]], c='#333', lw=0.8)
    a.scatter(year, q[1], s=8, fc='white', ec='#333', lw=0.5)
zero(a, 'y')
a.set(xlim=(2013.6, 2023.4), xticks=[2014, 2018, 2023], xticklabels=['14', '18', '23'], xlabel='Year', ylabel='Difference in I')
full = d[d.model.eq('MM')][['year', 'weights', 'moran_i']].rename(columns={'moran_i': 'MM_I'})
relative = d.merge(full, on=['year', 'weights'], validate='many_to_one')
relative = relative[relative.model.ne('MM')].copy()
relative['difference_from_MM'] = relative.moran_i - relative.MM_I
assert len(relative) == 280
a = ax(f, 108, 199, 59, 18, 'Comparator −full MM', 'All280 comparator-minus-full residual I differences, split by weight definition')
for (weights, color) in [('queen', BLUE), ('knn8', RED)]:
    vals = np.sort(relative.loc[relative.weights.eq(weights), 'difference_from_MM'].to_numpy())
    a.step(vals, np.arange(1, len(vals) + 1) / len(vals), where='post', c=color, lw=1, label='Queen' if weights == 'queen' else '8NN')
zero(a)
a.set(ylim=(0, 1.02), xlabel='Difference in I', ylabel='Cumulative fraction')
a.legend(loc='lower right', frameon=False, fontsize=5.3)
table(OUT, 'All150_Paired_Weight_Indices.csv', paired)
table(OUT, 'All280_Comparator_Residual_Contrasts.csv', relative)
caption = 'Native residual dependence of the new eight-domain comparison. a–o, All ten annual Moran indices for every one of15methods under native Queen and symmetrized8-nearest-neighbour weights. p, All150 paired same-method/year indices. q,r, Every annual method value,with medians and empirical interquartile ranges. s, Complete Queen-minus8NN contrasts. t, Complete comparator-minus-full-model contrasts. All300tests use999fixed permutations; source tables retain permutation probabilities,false-discovery-adjusted probabilities and null summaries. IQRs describe variation across models,not confidence intervals. Weight matrices and native geometries match the frozen design; the residual values are recomputed from the new eight-domain held predictions.'
save(f, OUT, 'Residual_Eight_Domains20', caption, pins, data_axes=20, tests=300, permutations=999, paired_weight_values=150, comparator_contrasts=280, p_range=[float(d.p_permutation.min()), float(d.p_permutation.max())], q_range=[float(d.q_bh_all_300.min()), float(d.q_bh_all_300.max())])
